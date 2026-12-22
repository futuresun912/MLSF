function mlsf_v12_tests()
% Check both acceptance and rejection without using a benchmark dataset.
state = rng;
cleanup = onCleanup(@() rng(state));
rng(41,'twister');
o = struct('v12',true,'enhance',true,'maxFeatureFraction',.25, ...
    'rankCalibration',false,'size',1);
X = sparse([repmat(dec2bin(0:7)-'0',10,1) zeros(80,61)]);
Y = full(X(:,1:2)');
before = rng;
m = MLSF_train(X,Y,o);
assert(isequal(before,rng) && m.options.v11 && m.options.v10);
assert(m.solver.inner.skippedInnerHinge && m.solver.hingeGap<=1e-3);
assert(isequal(MLSF_predict(m,X),Y));
o.rankCalibration = true;
u = MLSF_train(X,Y,o);
assert(~isfield(u.solver.inner,'skippedInnerHinge') && isfield(u,'ranking'));
assert(isequal(MLSF_predict(u,X),Y));
% Repeated observations with unequal multiplicities have unequal costs.
% All inputs coincide, so the majority determines the intercept.
q = mlsf_hinge_v3(sparse(40,2),[ones(29,1);zeros(11,1)],true,true);
assert(q.bias>0 && q.gap<=1e-3);
q = mlsf_hinge_v3(sparse(40,2),[ones(11,1);zeros(29,1)],true,true);
assert(q.bias<0 && q.gap<=1e-3);

% A deliberately permissive reference produces many false positives.
% All labels have equal prior support and share the first two columns.
X = sparse(512,24);
Y = repmat([eye(32)+circshift(eye(32),1,1)],1,16);
T = logical(Y(:,1:128));
V = X(1:128,:);
m = struct('prior',mean(Y,2),'support',[],'nonempty',true);
m.options.classifier = 'ridge';
m.groups = {struct('labels',(1:32)')};
m.features = {[1 2]};
c = struct('mix',.35,'threshold',.10,'exponent',0,'bonus',0);
A = .12+.6*T;
[trial,S] = mlsf_sparse_v12(m,X,Y,V,T,A,A,c);
assert(trial.evidenceWeight==.25 && trial.validationRows==128);
assert(isequal(mlsf_decide(m,S,trial),T));
c.threshold = .5;
[keep,unused] = mlsf_sparse_v12(m,X,Y,V,T,A,A,c);
assert(isequal(keep,c) && isempty(unused));

% Exercise the optimized inference path with and without packed masks.
X = sparse(double(rand(520,100)<.074));
Y = full(X(:,1:40))';
o.rankCalibration = false;
o.size = 10;
m = MLSF_train(X,Y,o);
assert(all(m.sparsity.count<=25));
m.evidence = mlsf_evidence_v11(m,X,Y);
m.calibration = trial;
A = mlsf_scores(m,X);
H = mlsf_logit_v11(m,m.evidence,X);
expected = .75*A+.25./(1+exp(-H));
[P,S,R] = MLSF_predict(m,X,67);
[Q,B,C] = MLSF_predict(MLSF_pack(m),X,59,'sparse');
assert(isequal(P,full(Q)) && isequal(S,R) && isequal(B,C));
assert(max(abs(S(:)-B(:)))<1e-10 && max(abs(S(:)-expected(:)))<1e-10);
assert(isequal(P,double(mlsf_decide(m,S,trial))));
% No feature outside a group's direct support can affect its scores.
V = full(X(1:10,:));
V(:,setdiff(1:100,m.features{1})) = 1;
[~,J] = MLSF_predict(m,V);
assert(max(max(abs(J(m.groups{1}.labels,:)-S(m.groups{1}.labels,1:10))))<1e-10);
fprintf('V12 compact hinge, holdout, masked score and packed checks passed.\n');
end
