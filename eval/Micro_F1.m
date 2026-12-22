function MicroF1 = Micro_F1(test_targets,predict_targets)
%MICRO_F1 Pooled F1, returning zero when neither matrix has any positives.
[~,~,~,MicroF1] = Evaluation(predict_targets,test_targets);
end
