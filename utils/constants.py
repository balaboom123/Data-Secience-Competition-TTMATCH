# utils/constants.py
# Unify column naming conventions (snake_case as primary)
CANONICAL_MAP = {
    "rally_uid": ["rally_uid"],
    "sex": ["sex"],
    "match_id": ["match","match_id"],
    "game_number": ["numberGame","game_number"],
    "rally_id": ["rally_id"],
    "stroke_number": ["strickNumber","stroke_number"],
    "score_self": ["scoreSelf","score_self"],
    "score_opponent": ["scoreOther","score_opponent"],
    "server_won_point": ["serverGetPoint","server_won_point"],
    "player_self_id": ["gamePlayerId","player_self_id"],
    "player_opponent_id": ["gamePlayerOtherId","player_opponent_id"],
    "server_id": ["server_id","serveId","serverId"],
    "serve_number": ["serveNumber","serve_number"],
    "stroke_id": ["strickId","strokeId","stroke_id"],
    "hand_id": ["handId","hand_id"],
    "strength_id": ["strengthId","strength_id"],
    "spin_id": ["spinId","spin_id"],
    "point_id": ["pointId","point_id"],
    "action_id": ["actionId","action_id"],
    "let": ["let"],
    "position_id": ["positionId","position_id"],
}

# Suggested numerical/categorical columns (can override in config)
SUGGEST_NUMERIC = ["score_self","score_opponent","serve_number","game_number","stroke_number"]
SUGGEST_CATEGORICAL = ["sex","player_self_id","player_opponent_id","server_id",
                       "stroke_id","hand_id","strength_id","spin_id","position_id","let","server_won_point","point_id","action_id","server_won_point"]

# ---- Feature-engineering constants ----

# Action groups mapping
ACTION_GROUPS = {
    "attack": list(range(1, 8)),
    "control": list(range(8, 12)),
    "defense": list(range(12, 15)),
    "serve": list(range(15, 19)),
}
ACTION_GROUP_ID = {"unknown": 0, "attack": 1, "control": 2, "defense": 3, "serve": 4}
ACTION_ID_TO_GROUP_ID = {
    aid: ACTION_GROUP_ID["attack"] for aid in ACTION_GROUPS["attack"]
} | {
    aid: ACTION_GROUP_ID["control"] for aid in ACTION_GROUPS["control"]
} | {
    aid: ACTION_GROUP_ID["defense"] for aid in ACTION_GROUPS["defense"]
} | {
    aid: ACTION_GROUP_ID["serve"] for aid in ACTION_GROUPS["serve"]
}

# Use -1 as special code, consistent with config
DEFAULT_END_CODE = -1

# Short/Long split for pointId in [1..9]
# 1..3 = short(0), 4..9 = long(1) by default (tune if you like)
LONG_SHORT_THRESHOLD_POINTID = 3
