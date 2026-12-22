function [ExactM,HamS,MacroF1,MicroF1] = Evaluation(Pre_Labels,test_target)
%EVALUATION Evaluate binary L-by-N predictions against L-by-N targets.
% Hamming score is the fraction of correct label decisions. A label with
% no true or predicted positives contributes zero to the macro average.
validateattributes(Pre_Labels,{'numeric','logical'},{'real','2d','nonempty','binary'});
validateattributes(test_target,{'numeric','logical'}, ...
    {'real','binary','size',size(Pre_Labels)});
p = logical(Pre_Labels);
y = logical(test_target);
miss = p ~= y;
ExactM = (size(y,2)-nnz(any(miss,1)))/size(y,2);
if nargout < 2, return; end
HamS = (numel(y)-nnz(miss))/numel(y);
if nargout < 3, return; end
twiceTP = 2*full(sum(p & y,2));
den = full(sum(p,2)+sum(y,2));
MacroF1 = mean(twiceTP./max(1,den));
MicroF1 = sum(twiceTP)/max(1,sum(den));
end
