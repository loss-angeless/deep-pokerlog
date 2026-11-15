% This is for creating all the probability of an image associated to the suit of the card made by the Neural Network
nn("NAME OF THE NEURAL NETWORK", [X], Y, [hearts, clubs, spades]) :: suit(X, Y).

% Game rules: defining which suit beats the other
beats(hearts, clubs).
beats(spades, hearts).
beats(clubs, spades).

% Logic to determine the game outcome (Player 1, Player 2, or Draw)
% Player 1 wins if their suit beats Player 2's suit.
outcome(Suit1, Suit2, player1) :- beats(Suit1, Suit2).

% Player 2 wins if their suit beats Player 1's suit.
outcome(Suit1, Suit2, player2) :- beats(Suit2, Suit1).

% If both suits are the same, the result is a draw.
outcome(Suit, Suit, draw).

% Main predicate to evaluate the outcome starting from two images
play_game(Img1, Img2, Result) :- 
    suit(Img1, Suit1), 
    suit(Img2, Suit2), 
    outcome(Suit1, Suit2, Result).
    