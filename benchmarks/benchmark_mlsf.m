function R = benchmark_mlsf(dataDir,dataset,seed,opts,folds,outDir,splitMode)
%BENCHMARK_MLSF Five-fold cross-validation of MLSF.
%   R = benchmark_mlsf('data','medical') uses split seed 1 and all folds.
%   R = benchmark_mlsf(dataDir,dataset,seed,opts,folds,outDir) runs the
%   requested fold IDs in order. The model seed opts.seed defaults to 1.
%   Each row contains exact match, Hamming score, macro F1, micro F1,
%   training seconds and prediction seconds. A nonempty outDir writes
%   private MAT records with labels and indices, replacing matching files.
%   Append 'recorded' as argument 7 to replay the Octave test rows for seeds 1, 23, 41, 73, 109, 347, 811 and 1559
%   and MLSF draws on MATLAB. The default 'native' uses the host RNG.
if nargin < 7 || isempty(splitMode), splitMode='native'; end
splitMode = validatestring(splitMode,{'native','recorded'});
if nargin < 3 || isempty(seed), seed = 1; end
if nargin < 4 || isempty(opts), opts = struct(); end
if nargin < 5 || isempty(folds), folds = 1:5; end
if nargin < 6 || isempty(outDir), outDir = ''; end
if isstring(dataset) && isscalar(dataset), dataset = char(dataset); end
if isstring(outDir) && isscalar(outDir), outDir = char(outDir); end
if ~ischar(dataset) || ~isrow(dataset) || isempty(regexp(dataset,'^[A-Za-z0-9_-]+$','once'))
    error('MLSF:Dataset','Specify a dataset name without a path or extension.');
end
dataset = lower(dataset);
validateattributes(seed,{'numeric'},{'scalar','real','integer','>=',0,'<',2^32});
validateattributes(folds,{'numeric'},{'vector','nonempty','real','integer','>=',1,'<=',5});
if numel(unique(folds)) ~= numel(folds)
    error('MLSF:Folds','Choose distinct fold IDs from 1 through 5.');
end
if ~isstruct(opts) || ~isscalar(opts)
    error('MLSF:Options','Expected a scalar options struct.');
end
if ~isfield(opts,'seed'), opts.seed = 1; end
seed = double(seed);
folds = double(folds);
source = load(fullfile(dataDir,[dataset '.mat']),'data','target');
validateattributes(source.data,{'numeric','logical'},{'2d','nonempty','real','finite'});
N = size(source.data,1);
validateattributes(source.target,{'numeric','logical'},{'2d','nonempty','real','binary','ncols',N});
if N < 5, error('MLSF:Data','Five folds require at least five rows.'); end
X = double(source.data);
Y = double(source.target);
clear source
if ~isempty(outDir) && ~exist(outDir,'dir')
    [ok,msg] = mkdir(outDir);
    if ~ok, error('MLSF:Output','%s',msg); end
end

root = fileparts(fileparts(mfilename('fullpath')));
oldPath = path;
oldState = rng;
pathGuard = onCleanup(@() path(oldPath));
rngGuard = onCleanup(@() rng(oldState));
addpath(root,fullfile(root,'eval'));
if strcmp(splitMode,'recorded')
    if ~ismember(seed,[1 23 41 73 109 347 811 1559]), error('Replay:Seed','Recorded splits require seed 1, 23, 41, 73, 109, 347, 811 or 1559.'); end
    saved = load(fullfile(root,'benchmarks',sprintf('outer_seed%d.mat',seed)));
    if ~isfield(saved,dataset), error('Replay:Name','No recorded split for this name.'); end
    plan = saved.(dataset);
    if ~isequal(double(plan.shape(:))',[N size(X,2) size(Y,1)])
        error('Replay:Shape','Input dimensions differ from the recorded dataset.');
    end
    ids = double(plan.ids(:))';
    if isempty(ids), ids=1:N; end
    order = double(plan.order(:))';
    if numel(unique(ids))~=numel(ids) || any(ids<1 | ids>N) || ...
            ~isequal(sort(order),1:numel(ids))
        error('Replay:Invalid','Invalid row selection or permutation.');
    end
else
    ids = 1:N;
    % Draw a fixed subset once per split seed before assigning folds.
    if N > 8000 && any(strcmp(dataset,{'mediamill','corel16k1','corel16k2'}))
        rng(seed,'twister');
        ids = randperm(N,8000);
    end
    rng(seed,'twister');
    order = randperm(numel(ids));
end
R = zeros(numel(folds),6);
for i = 1:numel(folds)
    fold = folds(i);
    test = order(fold:5:end);
    keep = true(1,numel(ids));
    keep(test) = false;
    trainIdx = ids(keep);
    testIdx = ids(test);
    timer = tic;
    model = MLSF_train(X(trainIdx,:),Y(:,trainIdx),opts);
    trainSeconds = toc(timer);
    timer = tic;
    pred = MLSF_predict(model,X(testIdx,:));
    predictSeconds = toc(timer);
    truth = Y(:,testIdx);
    [em,hs,ma,mi] = Evaluation(pred,truth);
    metrics = [em hs ma mi];
    R(i,:) = [metrics trainSeconds predictSeconds];
    if ~isempty(outDir)
        rec = struct('trainIdx',trainIdx,'testIdx',testIdx,'pred',logical(pred), ...
            'truth',logical(truth),'metrics',metrics,'trainSeconds',trainSeconds, ...
            'predictSeconds',predictSeconds,'opts',opts,'seed',seed,'fold',fold, ...
            'dataset',dataset);
        rec.features = model.features;
        rec.membership = model.membership;
        rec.solver = model.solver;
        rec.settings = model.options;
        rec.calibration = model.calibration;
        rec.splitMode = splitMode;
        file = fullfile(outDir,sprintf('%s_%d_%d.mat',dataset,seed,fold));
        save(file,'-struct','rec','-v7');
    end
    clear model
end
end
