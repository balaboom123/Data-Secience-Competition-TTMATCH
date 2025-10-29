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
