function [pred,scores,model] = MLSF(X,Y,Xt,opts)
%MLSF Learn meta-label-specific features and predict labels for test rows.
%   pred = MLSF(X,Y,Xt,opts) accepts N-by-D predictors and L-by-N labels.
%   [pred,scores,model] also returns L-by-Nt scores and a reusable model.
%   See MLSF_train for options. Ground truth for test rows is never used.
if nargin < 4, opts = struct(); end
model = MLSF_train(X,Y,opts);
[pred,scores] = MLSF_predict(model,Xt);
end
