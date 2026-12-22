function mlsf_v13_tests()
%MLSF_V13_TESTS Exercise both calibration paths and the sparse caches.
state=rng;
cleanup=onCleanup(@() rng(state));
rng(432,'twister');
opts=struct('v13',true,'enhance',true,'maxFeatureFraction',.25);

% Ridge smoothing must use the same bandwidth in the fit and projection.
X=randn(168,24);
Y=double(X(:,[4 7 9])'>0);
before=rng;
m=MLSF_train(X,Y,opts);
assert(isequal(before,rng) && m.options.v12 && m.options.v13);
assert(numel(m.features)==1 && numel(m.features{1})<=6);
q=m.groups{1};
assert(q.smooth && m.calibration.validationRows==34);
Xtest=X(1:31,:);
V=Xtest(:,m.features{1});
Z=max(-5,min(5,(V-q.center)./q.scale))/sqrt(size(V,2))/sqrt(2);
expected=mlsf_kernel(Z,q.centres,true)*q.weights+q.intercept;
raw=mlsf_scores(m,Xtest);
assert(max(max(abs(raw'-expected)))<1e-10);
U=Xtest;
U(:,setdiff(1:24,m.features{1}))=-100;
assert(isequal(MLSF_predict(m,U,7),MLSF_predict(m,Xtest,7)));

% Identical train rows exercise the compressed hinge branch. Score
% calibration is independent of optional ranking for the same hinge fit.
X=sparse([repmat(dec2bin(0:7)-'0',24,1) zeros(192,61)]);
Y=full(X(:,1:2)');
opts.size=1;
m=MLSF_train(X,Y,opts);
assert(isfield(m.calibration,'hingeCounts'));
opts.rankCalibration=false;
u=MLSF_train(X,Y,opts);
assert(isequal(m.calibration,u.calibration));
[P,S]=MLSF_predict(m,X,15);
assert(isequal(P,Y) && isequal(P,MLSF_predict(u,X)));
assert(all(isfinite(S(:))) && all(u.sparsity.count<=16));

% The cache is training-only. Verify exact counts and held-out row order.
X=sparse(double(rand(540,96)<.08));
Y=full(X(:,1:36))';
opts.size=9;
opts.rankCalibration=true;
m=MLSF_train(X,Y,opts);
assert(~isfield(m,'trainCounts'));
h=mlsf_evidence_v11(m,X,Y);
cached=m;
cached.trainCounts=struct('joint',Y*X,'total',full(sum(X,1)));
assert(isequal(mlsf_evidence_v11(cached,X,Y),h));
V=X(1:101,:);
[P,S,R]=MLSF_predict(m,V,27);
[Q,F,H]=MLSF_predict(MLSF_pack(m),V,53,'sparse');
assert(isequal(P,full(Q)) && max(abs(S(:)-F(:)))<1e-10 && max(abs(R(:)-H(:)))<1e-10);
z=mlsf_logit_v11(m,h,V);
t=Y(:,1:101);
d=mlsf_tune_v11(m,X,Y,V,t,S,m.ranking);
assert(isequal(d,mlsf_tune_v11(m,X,Y,V,t,S,m.ranking,z)));
fprintf('MLSF V13 support, smoothing, hinge and cache checks passed.\n');
end
