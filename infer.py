import os, json, yaml, argparse
import numpy as np
import pandas as pd
import torch

from utils.preprocess import canonicalize_cols, encode_cats, to_canonical_name
from utils.dataset import TTSequenceDataset, prepare_data, collate_sequence_batch
from models.ftt_multitask import MultiTaskFTT

def _build_inverse_vocab(vocab: dict):
    """
    Build inverse vocabulary mapping: token_index -> original_id.

    Note: Token index 0 is reserved for padding and should not appear in predictions.
          All valid token indices are >= 1.

    Args:
        vocab: Dictionary mapping original_id_str -> token_index

    Returns:
        Dictionary mapping token_index -> original_id (as int)
    """
    inv = {}
    for k, v in vocab.items():
        try:
            inv[int(v)] = int(k)
        except ValueError:
            # Skip non-numeric keys if any
            pass
    return inv

def main(cfg_path):
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = torch.device(cfg["device"] if torch.cuda.is_available() else "cpu")
    out_dir = cfg["log"]["out_dir"]

    # Load best checkpoint + vocab
    ckpt = torch.load(os.path.join(out_dir, "best.ckpt"), map_location="cpu")
    vocabs = json.load(open(os.path.join(out_dir,"vocab.json"),"r",encoding="utf-8"))

    # Inverse maps (class index -> original ID)
    inv_action = _build_inverse_vocab(vocabs["action_id"])
    inv_point  = _build_inverse_vocab(vocabs["point_id"])

    # Read test.csv
    test_csv = os.path.join(cfg["data"]["root"], cfg["data"]["test_csv"])
    df = pd.read_csv(test_csv)
    df = canonicalize_cols(df)

    group_key = to_canonical_name(cfg["data"]["group_key"])
    time_key  = to_canonical_name(cfg["data"]["time_key"])

    num_cols = ckpt["num_cols"]
    cat_cols = ckpt["cat_cols"]

    labels_map = {
        "action": to_canonical_name(cfg["data"]["labels"]["action"]),
        "point":  to_canonical_name(cfg["data"]["labels"]["point"]),
        "server": to_canonical_name(cfg["data"]["labels"]["server"]),
    }

    # Ensure label columns exist for preprocessing (dummy zeros)
    for col in [labels_map["action"], labels_map["point"], labels_map["server"]]:
        if col not in df.columns:
            df[col] = 0

    # Prepare + encode cats using saved vocab
    df = prepare_data(
        df,
        group_key=group_key,
        time_key=time_key,
        label_cols=[labels_map["action"], labels_map["point"], labels_map["server"]],
        end_code=cfg["data"]["end_code"]
    )

    df, card = encode_cats(df, vocabs, end_code=cfg["data"]["end_code"])

    # Load numeric scaler from training
    scaler = TTSequenceDataset.load_scaler(os.path.join(out_dir,"scaler.pkl"))

    # Build inference dataset/loader
    ds = TTSequenceDataset(
        df, num_cols, cat_cols, labels_map,
        group_key=group_key,
        time_key=time_key,
        max_stroke=cfg["data"]["max_stroke"],
        min_stroke=cfg["data"]["min_stroke"],
        use_variable_length=False,
        is_training=False,
        is_inference=True,
        scaler=scaler
    )

    loader = torch.utils.data.DataLoader(
        ds, batch_size=512, shuffle=False, num_workers=2,
        collate_fn=collate_sequence_batch
    )

    # Build model
    model = MultiTaskFTT(
        n_num_features=len(num_cols),
        cat_cardinalities=[card[c] for c in cat_cols],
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
        use_attention_pooling=cfg["model"]["use_attention_pooling"],
        attention_pooling_d_out=cfg["model"]["attention_pooling_d_out"],
        n_heads_attn_pooling=cfg["model"]["n_heads_attn_pooling"],
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    rows = []
    with torch.no_grad():
        for x_num, x_cat, attention_mask, y in loader:
            if x_num is not None: x_num = x_num.to(device)
            if x_cat is not None: x_cat = x_cat.to(device)
            attention_mask = attention_mask.to(device)

            out = model(x_num, x_cat, attention_mask)
            pred_action_idx = out["logits_action"].argmax(-1).cpu().numpy()  # token index
            pred_point_idx  = out["logits_point"].argmax(-1).cpu().numpy()   # token index
            pred_server_p = (out["logits_server"] > 0).long().cpu().numpy()
            # pred_server_p   = torch.sigmoid(out["logits_server"]).cpu().numpy()

            uids = y["rally_uid"].cpu().numpy()

            # Map back from token index -> original IDs
            # Note: Index 0 is PAD token and should never be predicted (if it is, use 0 as fallback)
            for uid, s, p_idx, a_idx in zip(uids, pred_server_p, pred_point_idx, pred_action_idx):
                a = int(inv_action.get(int(a_idx), 0))
                p = int(inv_point.get(int(p_idx), 0))
                rows.append((int(uid), float(s), int(p), int(a)))

    sub = pd.DataFrame(rows, columns=["rally_uid","serverGetPoint","pointId","actionId"])
    # One row per rally_uid
    sub = sub.drop_duplicates(subset=["rally_uid"], keep="last").sort_values("rally_uid")
    out_path = os.path.join(out_dir, "submission.csv")
    sub.to_csv(out_path, index=False)
    print("Saved:", out_path)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run inference on test data")
    parser.add_argument("--config", type=str, required=True, help="Path to config YAML file")
    args = parser.parse_args()
    main(args.config)
