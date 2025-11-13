import os, yaml, json, random, shutil
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from utils.preprocess import canonicalize_cols, build_vocabs, save_vocabs, encode_cats, build_and_encode_cats, to_canonical_list, to_canonical_name
from utils.dataset import TTSequenceDataset, prepare_data, collate_sequence_batch
from utils.metrics import macro_f1_score, roc_auc_binary
from utils.train_utils import train_one_epoch, make_scheduler, MetricsLogger
from models.ftt_multitask import MultiTaskFTT
from models.losses import MultiTaskLoss

def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

def main(cfg_path="configs/default.yaml"):
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    set_seed(cfg["seed"])
    device = torch.device(cfg["device"] if torch.cuda.is_available() else "cpu")
    out_dir = cfg["log"]["out_dir"]; os.makedirs(out_dir, exist_ok=True)

    # Copy config file to output directory for inference
    shutil.copy(cfg_path, os.path.join(out_dir, "config.yaml"))

    # Load & canonicalize training data
    train_csv = os.path.join(cfg["data"]["root"], cfg["data"]["train_csv"])
    df_train = pd.read_csv(train_csv)
    df_train = canonicalize_cols(df_train)

    group_key = to_canonical_name(cfg["data"]["group_key"])
    time_key  = to_canonical_name(cfg["data"]["time_key"])
    num_cols  = to_canonical_list(cfg["data"]["numeric_cols"])
    cat_cols  = to_canonical_list(cfg["data"]["categorical_cols"])
    labels_map = {
        "action": to_canonical_name(cfg["data"]["labels"]["action"]),
        "point":  to_canonical_name(cfg["data"]["labels"]["point"]),
        "server": to_canonical_name(cfg["data"]["labels"]["server"]),
    }

    # Drop cols (but keep group/time)
    for c in cfg["data"]["id_cols"] + cfg["data"]["drop_cols"]:
        canon_c = to_canonical_name(c)
        if canon_c in df_train.columns and canon_c not in (group_key, time_key):
            df_train.drop(columns=[canon_c], inplace=True)

    # Prepare sequences with feature engineering & get expanded feature lists
    # This will engineer features BEFORE filtering end_code rows
    df_train, num_cols, cat_cols = prepare_data(
        df_train,
        group_key=group_key,
        time_key=time_key,
        label_cols=[labels_map["action"], labels_map["point"], labels_map["server"]],
        end_code=cfg["data"]["end_code"],
        base_num_cols=num_cols,
        base_cat_cols=cat_cols,
        add_engineered=True,
        return_feature_lists=True
    )

    # Build vocabulary from training data (including new engineered features) and encode
    df_train, cardinalities, vocabs = build_and_encode_cats(
        df_train, cat_cols, end_code=cfg["data"]["end_code"]
    )

    # Save vocabulary for inference
    save_vocabs(vocabs, os.path.join(out_dir, "vocab.json"))

    # Check if external validation CSV is provided
    val_csv_config = cfg["data"].get("val_csv")
    use_external_val = val_csv_config is not None and val_csv_config != ""

    if use_external_val:
        # Load external validation data
        val_csv = os.path.join(cfg["data"]["root"], val_csv_config)
        if not os.path.exists(val_csv):
            print(f"Warning: val_csv '{val_csv}' not found. Falling back to split from training data.")
            use_external_val = False

    if use_external_val:
        print(f"Using external validation data from {val_csv}")
        # Use all training data for training
        df_tr = df_train.reset_index(drop=True)

        # Load and process validation data
        df_val = pd.read_csv(val_csv)
        df_val = canonicalize_cols(df_val)

        # Drop same columns as training
        for c in cfg["data"]["id_cols"] + cfg["data"]["drop_cols"]:
            canon_c = to_canonical_name(c)
            if canon_c in df_val.columns and canon_c not in (group_key, time_key):
                df_val.drop(columns=[canon_c], inplace=True)

        # Prepare validation sequences with same feature engineering
        df_val, _, _ = prepare_data(
            df_val,
            group_key=group_key,
            time_key=time_key,
            label_cols=[labels_map["action"], labels_map["point"], labels_map["server"]],
            end_code=cfg["data"]["end_code"],
            base_num_cols=num_cols,
            base_cat_cols=cat_cols,
            add_engineered=True,
            return_feature_lists=True
        )

        # Encode validation categories using training vocabs
        df_va, _ = encode_cats(df_val, vocabs, end_code=cfg["data"]["end_code"])
        df_va = df_va.reset_index(drop=True)
    else:
        # Split from training data
        split_col = to_canonical_name(cfg["split"]["group_col"])
        if cfg["split"]["strategy"] == "group" and split_col in df_train.columns:
            groups = df_train[split_col].values
            uniq = np.unique(groups)
            np.random.shuffle(uniq)
            n_val = int(max(1, len(uniq) * cfg["split"]["test_size"]))
            val_groups = set(uniq[:n_val])
            tr_idx = [i for i, g in enumerate(groups) if g not in val_groups]
            va_idx = [i for i, g in enumerate(groups) if g in val_groups]
        else:
            idx = np.arange(len(df_train)); np.random.shuffle(idx)
            n_val = int(len(idx) * cfg["split"]["test_size"])
            va_idx = idx[:n_val].tolist(); tr_idx = idx[n_val:].tolist()

        df_tr = df_train.iloc[tr_idx].reset_index(drop=True)
        df_va = df_train.iloc[va_idx].reset_index(drop=True)

    # Datasets / loaders
    ds_tr = TTSequenceDataset(
        df_tr, num_cols, cat_cols, labels_map,
        group_key=group_key, time_key=time_key,
        max_stroke=cfg["data"]["max_stroke"],
        min_stroke=cfg["data"]["min_stroke"],
        use_variable_length=cfg["data"]["use_variable_length"],
        is_training=True, is_inference=False, scaler=None
    )
    ds_va = TTSequenceDataset(
        df_va, num_cols, cat_cols, labels_map,
        group_key=group_key, time_key=time_key,
        max_stroke=cfg["data"]["max_stroke"],
        min_stroke=cfg["data"]["min_stroke"],
        use_variable_length=False,
        is_training=False, is_inference=False, scaler=ds_tr.scaler
    )
    ds_tr.save_scaler(os.path.join(out_dir, "scaler.pkl"))

    loader_tr = DataLoader(
        ds_tr, batch_size=cfg["train"]["batch_size"], shuffle=True,
        num_workers=cfg["train"]["num_workers"], pin_memory=True,
        drop_last=True, collate_fn=collate_sequence_batch
    )
    loader_va = DataLoader(
        ds_va, batch_size=cfg["train"]["batch_size"], shuffle=False,
        num_workers=cfg["train"]["num_workers"], pin_memory=True,
        drop_last=False, collate_fn=collate_sequence_batch
    )

    # Model
    model = MultiTaskFTT(
        n_num_features=len(num_cols),
        cat_cardinalities=[cardinalities[c] for c in cat_cols],
        d_token=cfg["model"]["d_token"],
        n_blocks=cfg["model"]["n_blocks"],
        n_heads=cfg["model"]["n_heads"],
        attention_dropout=cfg["model"]["attention_dropout"],
        ffn_hidden_factor=cfg["model"]["ffn_hidden_factor"],
        ffn_dropout=cfg["model"]["ffn_dropout"],
        residual_dropout=cfg["model"]["residual_dropout"],
        last_layer_query_idx=cfg["model"]["last_layer_query_idx"],
        n_classes_action=cfg["heads"]["n_classes_action"],
        n_classes_point=cfg["heads"]["n_classes_point"],
        use_temporal_model=cfg["model"]["use_temporal_model"],
        n_temporal_blocks=cfg["model"]["n_temporal_blocks"],
        n_temporal_heads=cfg["model"]["n_temporal_heads"],
        temporal_dropout=cfg["model"]["temporal_dropout"],
        use_attention_pooling= cfg["model"]["use_attention_pooling"],
        attention_pooling_d_out=cfg["model"]["attention_pooling_d_out"],
        n_heads_attn_pooling=cfg["model"]["n_heads_attn_pooling"],
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")

    # Loss / Optim / Sched
    loss_fn = MultiTaskLoss(
        w_action=cfg["loss"]["w_action"],
        w_point=cfg["loss"]["w_point"],
        w_server=cfg["loss"]["w_server"],
        label_smoothing=cfg["loss"]["label_smoothing"],
        server_pos_weight=cfg["heads"]["server_pos_weight"],
        action_class_weight=None,
        point_class_weight=None
    )
    optim = torch.optim.AdamW(model.parameters(), lr=cfg["train"]["lr"], weight_decay=cfg["train"]["weight_decay"])
    sched = make_scheduler(optim, cfg["train"])

    # Initialize metrics logger
    metrics_logger = MetricsLogger(os.path.join(out_dir, "training_metrics.csv"))

    # Train loop + early stop (monitor F1a+F1p+AUC)
    best_score, patience = -1.0, 0
    for epoch in range(1, cfg["train"]["epochs"] + 1):
        tr_meter = train_one_epoch(model, loss_fn, loader_tr, optim, device, grad_clip=cfg["train"]["grad_clip_norm"])

        # Validation
        model.eval()
        all_pa=[]; all_pp=[]; all_ps=[]; all_ya=[]; all_yp=[]; all_ys=[]
        with torch.no_grad():
            for batch in loader_va:
                x_num, x_cat, attention_mask, y = batch
                if x_num is not None: x_num = x_num.to(device)
                if x_cat is not None: x_cat = x_cat.to(device)
                attention_mask = attention_mask.to(device)
                y = {k: v.to(device) for k, v in y.items()}

                out = model(x_num, x_cat, attention_mask)
                pa = out["logits_action"].argmax(-1).cpu().numpy()
                pp = out["logits_point"].argmax(-1).cpu().numpy()
                ps = torch.sigmoid(out["logits_server"]).cpu().numpy()

                all_pa.append(pa); all_pp.append(pp); all_ps.append(ps)
                all_ya.append(y["y_action"].cpu().numpy())
                all_yp.append(y["y_point"].cpu().numpy())
                all_ys.append(y["y_server"].cpu().numpy())

        pa = np.concatenate(all_pa); pp = np.concatenate(all_pp); ps = np.concatenate(all_ps)
        ya = np.concatenate(all_ya); yp = np.concatenate(all_yp); ys = np.concatenate(all_ys)

        # Macro F1 needs class count (includes UNK)
        f1a = macro_f1_score(ya, pa, cfg["heads"]["n_classes_action"])
        f1p = macro_f1_score(yp, pp, cfg["heads"]["n_classes_point"])
        auc = roc_auc_binary(ys, ps)
        combo = 0.4*f1a + 0.4*f1p + 0.2*auc

        # Get current learning rate
        current_lr = optim.param_groups[0]['lr']

        # Log metrics
        metrics_logger.log({
            "epoch": epoch,
            "lr": current_lr,
            "train_loss": tr_meter['loss'],
            "train_loss_action": tr_meter['la'],
            "train_loss_point": tr_meter['lp'],
            "train_loss_server": tr_meter['ls'],
            "val_f1_action": f1a,
            "val_f1_point": f1p,
            "val_auc_server": auc,
            "val_score_combined": combo
        })

        print(f"[{epoch:02d}] tr_loss={tr_meter['loss']:.4f} | F1(action)={f1a:.4f} F1(point)={f1p:.4f} AUC(server)={auc:.4f} | score={combo:.4f}")

        if sched is not None:
            sched.step()

        if combo > best_score:
            best_score = combo
            patience = 0
            torch.save(
                {
                    "model": model.state_dict(),
                    "cfg": cfg,
                    "cardinalities": cardinalities,
                    "num_cols": num_cols,
                    "cat_cols": cat_cols,
                },
                os.path.join(out_dir, "best.ckpt")
            )
        else:
            patience += 1
            if patience >= cfg["train"]["early_stop_patience"]:
                print("Early stopping.")
                break

if __name__ == "__main__":
    main()
