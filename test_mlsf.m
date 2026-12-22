function test_mlsf()
%TEST_MLSF Regression tests for the toolbox-free MATLAB implementation.
%   No external datasets, LIBSVM installation or random seed are needed.
check_binary_metrics();
state = rng;
restore = onCleanup(@() rng(state));
rng(7,'twister');
check_admm();
check_groups();
check_chain(48,9);
check_chain(10,19);
check_prediction();
check_edges();
mlsf_revision_tests();
mlsf_v5_tests();
mlsf_v6_tests();
mlsf_v7_tests();
mlsf_v8_tests();
mlsf_v9_tests();
mlsf_v10_tests();
mlsf_v11_tests();
mlsf_v12_tests();
mlsf_v13_tests();
mlsf_refine_tests();
mlsf_rank_tests();
mlsf_decode_tests();
mlsf_text_tests();
mlsf_pack_tests();
fprintf('MLSF checks passed.\n');
end

function check_admm()
% For X = I, Lasso has a closed-form solution via soft thresholding.
Y = [1 0 1 0 1 0; 0 1 0 1 0 1; 0 0 1 1 0 0];
groups = [1;2;2];
Z = [Y(1,:)' [0;1;2;3;0;1]/3];
expected = max(0,Z-.1);
[V,info] = MLSF_LASSO(eye(6),Y,2,groups,.1,1);
assert(info.converged && info.iterations>1 && info.iterations<=100);
assert(info.primal<=info.primalTolerance && info.dual<=info.dualTolerance);
assert(max(abs(V(:)-expected(:)))<.002);
obj = .5*norm(V-Z,'fro')^2+.1*sum(abs(V(:)));
assert(abs(obj-info.objective)<1e-12);
% Zero columns change the system dimension and exercise the dual solve.
[W,dual] = MLSF_LASSO(sparse([eye(6) zeros(6,5)]),Y,2,groups,.1,1);
assert(dual.converged && all(all(W(7:end,:)==0)));
assert(max(max(abs(W(1:6,:)-expected)))<.002);
[~,early] = MLSF_LASSO(eye(6),Y,2,groups,.1,1,1);
assert(early.iterations==1 && ~early.converged);
assert(early.dual>early.dualTolerance || early.primal>early.primalTolerance);
% Bit 61 masks low bits in a double integer. They must still sort as
% four distinct patterns, with the first label the least significant.
bits = false(61,6);
bits(61,:) = true;
bits(1:2,:) = Y(2:3,:);
rankFit = MLSF_LASSO(eye(6),bits,1,ones(61,1),0,1);
assert(max(abs(rankFit-Z(:,2)))<5e-4);
constant = MLSF_LASSO(eye(6),ones(3,6),1,ones(3,1),0,1);
assert(~any(constant));
reject(@() MLSF_LASSO(eye(6),Y,2,[1;1;1],.1,1));
reject(@() MLSF_LASSO(eye(6),Y,2,groups,.1,0));
end

function check_groups()
% Equal-threshold Jaccard edges form two disconnected components. A
% single-positive isolate and a zero label must each receive a group too.
X = eye(6);
Y = [X([1 1 2 2 3],:);zeros(1,6)];
before = rng;
id = MLSF_META(X,Y,1,1,2);
assert(isequal(before,rng));
assert(isequal(size(id),[6 1]));
assert(id(1)==id(2) && id(3)==id(4) && id(1)~=id(3));
assert(isequal(sort(unique(id)),[1;2]));
assert(isequal(id,MLSF_META(sparse(X),sparse(Y),1,1,2)));
for k=[1 2 4 6]
    g = MLSF_META(X,zeros(6),.8,.01,k);
    assert(isequal(unique(g),(1:k)'));
    sizes = accumarray(g,1);
    assert(max(sizes)-min(sizes)<=1);
end
reject(@() MLSF_META(X,Y,.8,.1,7));
end

function check_chain(n,d)
% Verify the shared Schur-complement solve against independent fits of
% [centered features, preceding centered labels] in each chain prefix.
X = double(rand(n,d)>.45);
T = double(rand(13,d)>.45);
Y = double(rand(n,6)>.6);
Y(:,3) = Y(:,1);
Y(:,6) = 1;
q = mlsf_ridge(X,Y,true,32);
q.labels = (1:size(Y,2))';
model.prior = mean(Y,1)';
model.groups = {q};
model.features = {1:d};
[a,b] = mlsf_scores(model,T);
energy = mean(sum(X.^2,2));
F = X./sqrt(energy+sum(X.^2,2));
Ft = T./sqrt(energy+sum(T.^2,2))-mean(F,1);
F = F-mean(F,1);
Z = Y-mean(Y,1);
base = Ft*((F'*F+.18*eye(d))\(F'*Z))+mean(Y,1);
assert(norm(base-a','fro')<1e-9);
assert(isequal(sort(q.order),1:size(Y,2)));
assert(norm(tril(q.chain),'fro')<1e-12);
past = [];
decisions = zeros(size(b'));
for j=q.order
    A = [F Z(:,past)];
    reg = diag([.18*ones(1,d) ones(1,numel(past))]);
    coeff = (A'*A+reg)\(A'*Z(:,j));
    V = [Ft decisions(:,past)-mean(Y(:,past),1)];
    score = V*coeff+mean(Y(:,j));
    assert(norm(score-b(j,:)')<1e-9);
    decisions(:,j) = score>=.5;
    past = [past j]; %#ok<AGROW>
end
end

function check_prediction()
for binary=[false true]
    X = randn(70,18);
    if binary, X = double(X>.25); end
    X(:,end) = 0;
    Y = [X(:,1:5)>0 X(:,1)>X(:,3) false(70,1) true(70,1)]';
    A = X(1:55,:);
    T = X(56:end,:);
    Y = Y(:,1:55);
    opts = struct('seed',33,'size',3,'maxFeatureFraction',.25,'kernelLimit',16);
    before = rng;
    [p,s,m] = MLSF(A,Y,T,opts);
    assert(isequal(before,rng));
    assert(isequal(size(p),[8 15]) && isequal(size(s),size(p)));
    assert(all(p(:)==0 | p(:)==1) && all(isfinite(s(:))));
    assert(~any(p(7,:)) && all(p(8,:)));
    assert(m.calibration.validationRows==11);
    m2 = MLSF_train(A,Y,opts);
    assert(isequal(m.features,m2.features) && isequal(m.calibration,m2.calibration));
    assert(isequal(p,MLSF_predict(m2,T)));
    for batch=[1 4 100]
        [u,v] = MLSF_predict(m,sparse(T),batch);
        assert(isequal(p,u) && max(abs(s(:)-v(:)))<1e-9);
        [sp,sv] = MLSF_predict(m,sparse(T),batch,'sparse');
        assert(issparse(sp) && isa(sp,'double') && ~issparse(sv));
        assert(isequal(u,full(sp)) && isequal(v,sv));
        assert(isequal(p,full(MLSF_predict(m,T,batch,'sparse'))));
    end
    assert(isequal(p,[MLSF_predict(m,T(1,:)) MLSF_predict(m,T(2:end,:))]));
    count = cellfun(@numel,m.features);
    assert(isequal(count,m.sparsity.count) && all(count<=4));
    assert(m.sparsity.budget==4 && m.sparsity.maxFraction<=.25);
    assert(m.sparsity.meanFraction==mean(count(m.membership))/size(A,2));
    assert(m.sparsity.unionFraction==numel(unique([m.features{:}]))/size(A,2));
    assert(any(count>0));
    for k=1:numel(m.groups)
        f = m.features{k};
        assert(numel(f)==numel(unique(f)) && all(f>=1 & f<size(A,2)));
        labels = find(m.membership==k);
        assert(isequal(labels,m.groups{k}.labels));
        % Outside the direct mask, changing all inputs leaves this
        % group's scores fixed. Final nonempty correction may span groups.
        changed = T+7;
        changed(:,f) = T(:,f);
        [~,s2] = MLSF_predict(m,changed);
        assert(isequal(s(labels,:),s2(labels,:)));
    end
    assert(~issparse(p) && ~issparse(MLSF_predict(m,T,[],'dense')));
    assert(isequal(p,full(MLSF_predict(m,T,[],'sparse'))));
    [empty,sc] = MLSF_predict(m,zeros(0,m.dimension));
    assert(~issparse(empty) && isequal(size(empty),[8 0]) && isequal(size(sc),[8 0]));
    [empty,sc] = MLSF_predict(m,sparse(0,m.dimension),3,'sparse');
    assert(issparse(empty) && ~issparse(sc) && isequal(size(empty),[8 0]));
    assert(isequal(size(sc),[8 0]));
    reject(@() MLSF_predict(m,T,2,'invalid'));
    reject(@() MLSF_predict(m,T,0,'sparse'));
    reject(@() MLSF_predict(m,zeros(0,m.dimension+1),3,'sparse'));
    reject(@() MLSF_predict(m,T,0));
    reject(@() MLSF_predict(m,T,1.5));
    reject(@() MLSF_predict(m,T(:,1:end-1)));
    reject(@() MLSF_predict(m,T,Inf));
end
end

function check_edges()
[p,s,m] = MLSF(zeros(6,3),[ones(1,6);zeros(1,6)],ones(2,3));
assert(isequal(p,[1 1;0 0]) && isequal(p,s));
assert(m.sparsity.unionFraction==0 && m.calibration.validationRows==0);
assert(isequal(MLSF(1,0,1),0) && isequal(MLSF(1,1,1),1));
% With no selected predictors a nonempty training set still requires
% a positive eligible label, even when every prior is below 0.5.
Y = [zeros(1,6);eye(3) eye(3)];
X = [eye(6) eye(6)];
[p,~,m] = MLSF(sparse(X),sparse(Y),sparse(X),struct('gamma',1e4,'size',1));
assert(~any(p(1,:)) && all(sum(p,1)==1) && all(m.sparsity.count==0));
reject(@() MLSF_train(X,Y'));
reject(@() MLSF_train(X,2*Y));
reject(@() MLSF_train(X,Y,struct('maxFeatureFraction',0)));
reject(@() MLSF_train(X,Y,struct('size',1.5)));
reject(@() MLSF_train(X,Y,struct('unknown',1)));
reject(@() MLSF_train(X,Y,struct('v5',true)));
reject(@() MLSF_train(X,Y,struct('v7',true)));
reject(@() MLSF_train(X,Y,struct('v8',true)));
reject(@() MLSF_train(X,Y,struct('v9',true)));
reject(@() MLSF_train(X,Y,struct('v10',true)));
reject(@() MLSF_train(X,Y,struct('rankCalibration',true,'enhance',true)));
reject(@() MLSF_train(X,Y,struct('v10',true,'enhance',true,'rankCalibration',.5)));
reject(@() MLSF_train(X,Y,struct('enhance',true,'v10',2)));
reject(@() MLSF_train(X,Y,struct('enhance',true,'v10',true,'v6Tail',true)));
reject(@() MLSF_train(X,Y,struct('enhance',true,'v10',true,'conditionalRank',false)));
reject(@() MLSF_train(X,Y,struct('enhance',true,'v9',2)));
reject(@() MLSF_train(X,Y,struct('enhance',true,'v9',true,'conditionalRank',false)));
reject(@() MLSF_train(X,Y,struct('enhance',true,'v9',true,'v6Tail',true)));
reject(@() MLSF_train(X,Y,struct('enhance',true,'v8',true,'v6Tail',true)));
reject(@() MLSF_train(X,Y,struct('enhance',true,'v8',true,'conditionalRank',false)));
reject(@() MLSF_train(X,Y,struct('enhance',true,'v7',2)));
reject(@() MLSF_train(X,Y,struct('enhance',true,'conditionalRank',true)));
reject(@() MLSF_train(X,Y,struct('enhance',true,'v7',true, ...
    'conditionalRank',true,'coverageWeight',.1)));
reject(@() MLSF_train(X,Y,struct('enhance',true,'v5',2)));
reject(@() MLSF_predict(m,sparse([NaN zeros(1,m.dimension-1)])));
end

function reject(f)
try
    f();
catch
    return
end
error('MLSF:Test','Expected invalid input to be rejected.');
end

function check_binary_metrics()
before = path;
guard = onCleanup(@() path(before));
addpath(fullfile(fileparts(mfilename('fullpath')),'eval'));
P = sparse([1 0; 0 0]);
Y = logical([1 1; 0 0]);
[a,b,c,d] = Evaluation(P,Y);
v = [a b c d];
assert(max(abs(v-[.5 .75 1/3 2/3]))<1e-12);
P = zeros(3,4);
Y = P;
[a,b,c,d] = Evaluation(P,Y);
v = [a b c d];
assert(isequal(v,[1 1 0 0]));
end
