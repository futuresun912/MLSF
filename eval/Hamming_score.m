function HammingScore = Hamming_score(Pre_Labels,test_target)
%HAMMING_SCORE Fraction of correct decisions across all labels and examples.
[~,HammingScore] = Evaluation(Pre_Labels,test_target);
end
