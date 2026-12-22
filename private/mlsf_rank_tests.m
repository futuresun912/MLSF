function mlsf_rank_tests()
% Check score-only calibration against a hand-constructed ordering problem.
% Each row has one positive. Within-label ordering is perfect but label
% offsets are so different that the fourth label always ranks first.
Y = repmat(eye(4),1,50);
offset = (0:3)'/4;
m.prior = mean(Y,2);
m.ranking = mlsf_rank_fit(offset+.2*Y,Y,m.prior,800);
T = repmat(fliplr(eye(4)),1,13);
S = offset+.2*T;
R = mlsf_rank_apply(m,S);
assert(all(m.ranking.slope>=0) && all(isfinite(R(:))));
assert(all(R(:)>=0 & R(:)<=1));
[~,a] = max(S,[],1);
[~,b] = max(R,[],1);
[~,truth] = max(T,[],1);
assert(all(a==4) && all(b==truth));
assert(all(min(R+1-T,[],1)>max(R-T,[],1)));
% The constraint prevents an anti-correlated label from reversing order.
m.prior = [0;.5;1];
Y = [zeros(1,40);repmat([0 1],1,20);ones(1,40)];
m.ranking = mlsf_rank_fit(1-Y,Y,m.prior,160);
R = mlsf_rank_apply(m,repmat(-5:5,3,1));
assert(all(R(1,:)==0) && all(R(3,:)==1));
assert(all(diff(R(2,:))>=0) && all(isfinite(R(:))));

% A weak starting score ensures both alternative heads are selected.
% The holdout input and labels are permuted together to catch row mix-ups.
A = sparse(1:40,1+mod(1:40,4),ones(1,40),40,60);
B = full(A(:,1:4))';
V = A(8:-1:1,:);
T = B(:,8:-1:1);
S = zeros(size(T));
base = struct('threshold',.5,'exponent',0,'mix',.35,'bonus',0,'allowEmpty',true);
m.prior = mean(B,2);
m.options = struct('classifier','ridge','rankCalibration',true,'v6Tail',false);
m.nonempty = true;
m.support = [];
m.features = {1:4};
m.groups = {struct('labels',1:4,'prior',m.prior')};
[c,selected] = mlsf_v4_select(m,A,B,V,T,S,base,48);
assert(c.cubic && isequal(selected,mlsf_cubic_mix(mlsf_cubic_fit(m,A,B),V,S)));
[c,selected] = mlsf_v6_select(m,A,B,V,T,S,S,base,48);
assert(c.directV6 && isequal(selected,mlsf_blend_v6(mlsf_direct_v6(m,A,B),V,S)));

% For singleton binary groups the chain order has no effect. Reconstruct
% the calibration map independently from the exact inner training subset.
state = rng;
restore = onCleanup(@() rng(state));
rng(91,'twister');
X = sparse(double(rand(200,8)<.30));
Y = full(X(:,1:3))';
T = sparse(double(rand(33,8)<.30));
opts = struct('enhance',true,'v10',true,'seed',1,'size',1);
a = MLSF_train(X,Y,opts);
[p,s,r] = MLSF_predict(a,T);
assert(isequal(s,r) && ~isfield(a,'ranking'));
opts.rankCalibration = true;
before = rng;
b = MLSF_train(X,Y,opts);
assert(isequal(before,rng) && b.ranking.validationRows==40);
assert(isequal(a.groups,b.groups) && isequal(a.features,b.features));
assert(isequal(a.calibration,b.calibration) && isequal(a.solver,b.solver));
[q,t,u] = MLSF_predict(b,T);
assert(isequal(p,q) && isequal(s,t) && ~isequal(u,t));
assert(all(u(:)>=0 & u(:)<=1));
packed = MLSF_pack(b);
[qp,tp,up] = MLSF_predict(packed,T,7,'sparse');
assert(issparse(qp) && isequal(q,full(qp)));
assert(max(abs(t(:)-tp(:)))<1e-10 && max(abs(u(:)-up(:)))<1e-10);
[~,~,empty] = MLSF_predict(packed,T([],:),7,'sparse');
assert(isequal(size(empty),[3 0]));
rng(1,'twister');
order = randperm(200);
v = order(1:40);
train = order(41:end);
opts.calibrate = false;
inner = MLSF_train(X(train,:),Y(:,train),opts);
[~,s,r] = MLSF_predict(inner,X(v,:));
assert(isequal(s,r) && ~isfield(inner,'ranking'));
expected = mlsf_rank_fit(s,Y(:,v),inner.prior,numel(train));
assert(max(abs(expected.slope-b.ranking.slope))<1e-10);
assert(max(abs(expected.intercept-b.ranking.intercept))<1e-10);
assert(max(abs(expected.center-b.ranking.center))<1e-10);
opts.calibrate = true;
small = MLSF_train(X(1:20,:),Y(:,1:20),opts);
[~,s,r] = MLSF_predict(small,T);
assert(isequal(s,r) && ~isfield(small,'ranking'));
fprintf('V10 ranking order, holdout isolation, packing and raw score checks passed.\n');
end
