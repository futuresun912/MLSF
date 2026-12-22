function result = compare_paper(R,names,method)
%COMPARE_PAPER Compare unrounded means to ICPR Table II.
%   C = compare_paper(R,{'medical'});
%   R has one row per dataset, with exact match, Hamming score, Macro-F1,
%   Micro-F1 and optionally training and prediction seconds. All scores
%   are fractions and higher is better. Timings never affect the counts.
%   With no output, print the number of directly comparable scores met.
%   DOI 10.1109/ICPR.2016.7899867

if ischar(names) && isrow(names), names = {names}; end
if isstring(names), names = cellstr(names); end
if ~iscellstr(names) || ~isvector(names) || isempty(names)
    error('Paper:Names','Supply a nonempty list of dataset names.');
end
names = cellfun(@(x) lower(strtrim(x)),names(:),'UniformOutput',false);
if numel(unique(names)) ~= numel(names)
    error('Paper:Duplicate','Each dataset must appear once at most.');
end
validateattributes(R,{'numeric'},{'real','finite','2d','nrows',numel(names)});
if ~ismember(size(R,2),[4 6])
    error('Paper:Scores','Provide four metrics and optionally two times.');
end
scores = double(R(:,1:4));
validateattributes(scores,{'double'},{'>=',0,'<=',1});

% Keep all references outside the fitting and prediction paths.
file = fullfile(fileparts(mfilename('fullpath')),'paper_targets.csv');
fid = fopen(file,'rt');
if fid < 0, error('Paper:File','Missing paper_targets.csv.'); end
guard = onCleanup(@() fclose(fid));
header = 'method,dataset,metric,paper_mean,paper_sd,table,page,status';
if ~isequal(fgetl(fid),header)
    error('Paper:Header','Unexpected columns in paper_targets.csv.');
end
% Convert decimal strings separately to avoid rounding exact ties up in Octave.
t = textscan(fid,'%s%s%s%s%s%s%s%s','Delimiter',',');
methods = {'MLSF'};
if nargin < 3
    if numel(methods) > 1
        error('Paper:Method','Specify the method for this comparison.');
    end
    method = methods{1};
end
if isstring(method) && isscalar(method), method = char(method); end
if ~ischar(method) || ~isrow(method) || ~any(strcmpi(method,methods))
    error('Paper:Method','Expected %s.',strjoin(methods,' or '));
end
method = methods{strcmpi(method,methods)};
metrics = {'exact_match','hamming_score','macro_f1','micro_f1'};
selected = strcmp(t{1},method);
tasks = unique(t{2}(selected));
if numel(tasks) ~= 12 || nnz(selected) ~= 4*numel(tasks)
    error('Paper:File','Incomplete reference panel for %s.',method);
end
[known,idx] = ismember(names,tasks);
if ~all(known)
    error('Paper:Unknown','No reference for %s.',names{find(~known,1)});
end
[~,ds] = ismember(t{2}(selected),tasks);
[ok,col] = ismember(t{3}(selected),metrics);
if ~all(ok) || size(unique([ds col],'rows'),1) ~= numel(ds)
    error('Paper:File','Expected one result per dataset and metric.');
end
[~,order] = sort(sub2ind([numel(tasks),4],ds,col));
rows = find(selected);
rows = reshape(rows(order),[],4);
ref = str2double(t{4}(rows));
sd = str2double(t{5}(rows));
inferred = strcmp(t{8}(rows),'inferred');
expected = false(size(ref));
if any(~isfinite(ref(:)) | ref(:)<0 | ref(:)>1) || ...
        ~all(ismember(t{8}(selected),{'direct','inferred'})) || ...
        any(~isfinite(sd(:)) | sd(:)<0) || any(inferred(:) ~= expected(:))
    error('Paper:File','Invalid reference scores, deviations or status.');
end
result.method = method;
result.datasets = names;
result.metrics = metrics;
result.paperMean = ref(idx,:);
result.paperSD = sd(idx,:);
result.observed = scores;
result.delta = scores-result.paperMean;
result.inferred = inferred(idx,:);
result.direct = ~result.inferred;
result.met = result.direct & result.delta>=0;
result.hits = nnz(result.met);
result.total = nnz(result.direct);
if nargout == 0
    fprintf('%s meets %d/%d direct targets. %d inferred values excluded.\n', ...
        method,result.hits,result.total,nnz(result.inferred));
end
end
