function [R,comparison] = reproduce_mlsf(dataDir,outDir,variant,datasets,splitMode,seeds)
%REPRODUCE_MLSF Re-run one benchmark variant from the repository root.
%   The optional second output compares scores to published means.
%   Results have six columns per row and one row per dataset, in order.
%   Passing an empty output directory disables saving per-fold records.
%   A cell array of dataset names can override the default study list.
%   Pass [] for the full suite and 'recorded' as the fifth argument
%   to share fixed row indices across runtimes. Optional argument six
%   lists split seeds, e.g. [1 23 347 811 1559]. The learner seed stays 1.
if nargin<6, seeds=1; end
validateattributes(seeds,{'numeric'},{'vector','integer','nonempty','>=',0,'<',2^32});
if numel(unique(seeds))~=numel(seeds), error('Replay:Duplicate','Use distinct seeds.'); end
if nargin<5, splitMode='native'; end
if nargin<1, dataDir='prepared'; end
if nargin<2, outDir='runs'; end
if nargin<3, variant='final'; end
if strcmpi(variant,'enhanced'), variant='enhance'; end
if strcmpi(variant,'enhanced25'), variant='sparse'; end
variant = validatestring(variant,{'final','quarter','svm','cover','enhance','sparse','tail','v4','q4','v5','q5','v6','q6','direct6','qdirect6','v7','q7','rank7','qrank7','qrank8','rank8','qrank9','rank9','qrank10','rank10','qrank11','rank11','rank12','qrank12','rank13','qrank13'});
requested=variant;
useV13=strcmp(variant(end-1:end),'13');
useV12=useV13 || strcmp(variant(end-1:end),'12');
useV11=useV12 || strcmp(variant(end-1:end),'11');
if useV11, variant=[variant(1:end-2) '10']; end
names = {'emotions','scene','yeast','genbase','medical','enron','rcv1s1','rcv1s2', ...
    'mediamill','bibtex','corel16k1','corel16k2'};
switch variant
    case 'final'
        opts = struct();
    case 'quarter'
        opts = struct('maxFeatureFraction',.25);
    case 'cover'
        opts = struct('maxFeatureFraction',.25,'coverageWeight',.65);
    case 'enhance'
        opts = struct('enhance',true);
    case 'sparse'
        opts = struct('enhance',true,'maxFeatureFraction',.25);
    case {'direct6','qdirect6'}
        opts = struct('enhance',true,'v4',true,'v5',true,'v6',true,'v6Tail',false);
        if strcmp(variant,'qdirect6'), opts.maxFeatureFraction=.25; end
    case {'v7','q7','rank7','qrank7'}
        opts = struct('enhance',true,'v4',true,'v5',true,'v6',true,'v7',true);
        if any(strcmp(variant,{'rank7','qrank7'})), opts.conditionalRank=true; end
        if any(strcmp(variant,{'q7','qrank7'})), opts.maxFeatureFraction=.25; end
    case {'rank8','qrank8','rank9','qrank9','rank10','qrank10'}
        opts = struct('enhance',true,'v4',true,'v5',true,'v6',true,'v6Tail',false, ...
            'v7',true,'conditionalRank',true,'v8',true);
        if any(strcmp(variant,{'rank9','qrank9','rank10','qrank10'})), opts.v9=true; end
        if any(strcmp(variant,{'rank10','qrank10'})), opts.v10=true; end
        if any(strcmp(variant,{'qrank8','qrank9','qrank10'})), opts.maxFeatureFraction=.25; end
    case 'v6'
        opts = struct('enhance',true,'v4',true,'v5',true,'v6',true);
    case 'q6'
        opts = struct('enhance',true,'v4',true,'v5',true,'v6',true,'maxFeatureFraction',.25);
    case 'v5'
        opts = struct('enhance',true,'v4',true,'v5',true);
    case 'q5'
        opts = struct('enhance',true,'v4',true,'v5',true,'maxFeatureFraction',.25);
    case 'v4'
        opts = struct('enhance',true,'v4',true);
    case 'q4'
        opts = struct('enhance',true,'v4',true,'maxFeatureFraction',.25);
    case 'tail'
        opts = struct('enhance',true,'tailCalibration',true);
    case 'svm'
        opts = struct('classifier','libsvm','maxFeatureFraction',1);
        names = names(1:6);
end
if nargin>=4 && ~isempty(datasets), names=datasets; end
if useV11, opts.v11=true; end
if useV12, opts.v12=true; end
if useV13, opts.v13=true; end
variant=requested;
if ~isempty(outDir), outDir=fullfile(outDir,['MLSF_' variant]); end
R = zeros(numel(names),6);
for i=1:numel(names)
    rows=zeros(5*numel(seeds),6);
    for j=1:numel(seeds)
        rows(5*(j-1)+(1:5),:) = benchmark_mlsf(dataDir,names{i},seeds(j),opts,1:5,outDir,splitMode);
    end
    R(i,:) = mean(rows,1);
    fprintf('%-14s %.6f %.6f %.6f %.6f %.4f %.4f\n', names{i},R(i,:));
end
if nargout>1
    method = 'MLSF';
    comparison = compare_paper(R,names,method);
end
end
