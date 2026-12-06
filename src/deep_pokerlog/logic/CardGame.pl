% The neural predicate assigns suit probabilities to each card image.
nn(suit_net, [X], Y, [hearts, clubs, spades]) :: suit(X, Y).

% Game rules: which suit beats which.
beats(hearts, clubs).
beats(spades, hearts).
beats(clubs, spades).

% Determine the game outcome (Player 1, Player 2, or draw).
% Player 1 wins if their suit beats Player 2's suit.
outcome(Suit1, Suit2, player1) :- beats(Suit1, Suit2).

% Player 2 wins if their suit beats Player 1's suit.
outcome(Suit1, Suit2, player2) :- beats(Suit2, Suit1).

% If both suits are the same, the result is a draw.
outcome(Suit, Suit, draw).

% Determine the outcome from two card images.
play_game(Img1, Img2, Result) :-
    suit(Img1, Suit1),
    suit(Img2, Suit2),
    outcome(Suit1, Suit2, Result).
