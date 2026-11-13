"""Shared class order and rules for the fixed three-suit game."""

SUITS = ("hearts", "clubs", "spades")
OUTCOMES = ("player1", "draw", "player2")

RULES = {
    ("hearts", "clubs"): "player1",
    ("clubs", "spades"): "player1",
    ("spades", "hearts"): "player1",
    ("clubs", "hearts"): "player2",
    ("spades", "clubs"): "player2",
    ("hearts", "spades"): "player2",
    **{(suit, suit): "draw" for suit in SUITS},
}
