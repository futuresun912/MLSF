function R = demo_mlsf(opts)
%DEMO_MLSF Five-fold evaluation on the bundled medical data.
% Defaults to the enhanced preset. Pass struct() for base settings.
if nargin<1, opts=struct('enhance',true,'v12',true,'maxFeatureFraction',.5); end
root = fileparts(mfilename('fullpath'));
before = path;
guard = onCleanup(@() path(before));
addpath(fullfile(root,'benchmarks'));
R = benchmark_mlsf(fullfile(root,'data'),'medical',1,opts);
fprintf('MLSF / medical / five-fold mean\n');
fprintf('Exact match  %.5f   Hamming score  %.5f   Macro F1  %.5f   Micro F1  %.5f\n',mean(R(:,1:4),1));
fprintf('Fit  %.4f s   Predict  %.4f s   (mean per fold)\n',mean(R(:,5:6),1));
end
