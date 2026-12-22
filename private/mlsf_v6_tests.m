function mlsf_v6_tests()
% Both primal and dual direct heads must agree with the same masked solve.
state = rng;
guard = onCleanup(@() rng(state));
rng(806,'twister');
X = sparse(double(rand(17,52)<.16));
Y = double(rand(5,17)<.3);
m.features = {[3 5 7 9],13:42,[]};
m.groups = {struct('labels',[1 3]),struct('labels',[2 5]),struct('labels',4)};
m = mlsf_direct_v6(m,X,Y);
Q = zeros(5,17);
for j=1:2
    q=m.groups{j};
    A=full(X(:,m.features{j}));
    W=(A'*A+2*eye(size(A,2)))\(A'*Y(q.labels,:)');
    assert(norm(W-q.directV6,'fro')<1e-10);
    Q(q.labels,:)=(A*W)'/2;
end
P=mlsf_blend_v6(m,X,zeros(5,17));
assert(norm(P-Q,'fro')<1e-10);
outside=setdiff(1:52,[m.features{:}]);
X(:,outside)=1;
assert(isequal(P,mlsf_blend_v6(m,X,zeros(5,17))));
assert(~isfield(m.groups{3},'directV6'));

% Reject a second below-cut label and preserve every positive at the cut.
m.prior=[.06;.06;.03;0];
m.nonempty=false;
m.options.classifier='ridge';
m.options.v6Tail=true;
c=struct('threshold',.24,'exponent',.35,'tailExponent',.45, ...
    'singleRatio',.925,'allowEmpty',true,'bonus',0);
r=max(.04,min(4,m.prior/mean(m.prior)));
cut=.24*r.^.35;
cut(r<1)=.24*r(r<1).^.45;
S=cut.*[.95 .95 0 1.01 0; 0 .95 .9 .95 0; 0 0 1 0 .95; 0 0 0 0 0];
P=mlsf_decide(m,S,c);
assert(isequal(P,logical([1 0 0 1 0;0 0 0 0 0;0 0 1 0 1;0 0 0 0 0])));

% A wide holdout panel with a few isolated tail hits, and a mirror panel
% where promoting the same hits creates too many false positives.
m.prior=.04*ones(80,1);
base=struct('threshold',.35,'exponent',0,'mix',0,'bonus',0, ...
    'validationRows',110,'allowEmpty',true);
S=zeros(80,110);
S(1,1:10)=.23;
T=false(size(S));
T(1,1:10)=true;
T(2,:)=true;
z=sparse(120,10);
a=mlsf_v6_select(m,z,[],[],T,S,S,base,2200);
assert(isfield(a,'tailExponent') && a.singleRatio==.925);
m.options.v6Tail=false;
assert(isequal(mlsf_v6_select(m,z,[],[],T,S,S,base,2200),base));
m.options.v6Tail=true;
T(1,:)=false;
a=mlsf_v6_select(m,z,[],[],T,S,S,base,2200);
assert(isequal(a,base));

% End-to-end direct fitting on a low-density high-dimensional panel.
% Thirty one-hot columns keep the support above the hinge cutoff.
X=sparse(1:120,1+mod(1:120,30),ones(1,120),120,151);
Y=full(X(:,1:30))';
opts=struct('enhance',true,'v6',true,'size',30,'maxFeatureFraction',.25);
m=MLSF_train(X,Y,opts);
assert(m.options.v5 && m.options.v4 && m.sparsity.maxFraction<=.25);
assert(m.calibration.validationRows==24);
assert(m.sparsity.count>=19);
if isfield(m.calibration,'directV6') && m.calibration.directV6
    assert(isfield(m.groups{1},'directV6'));
end
[P,S]=MLSF_predict(m,X);
[Q,W]=MLSF_predict(m,X,19,'sparse');
assert(issparse(Q) && isequal(full(Q),P) && norm(S-W,'fro')<1e-10);
opts.v6Tail=false;
z=MLSF_train(X,Y,opts);
assert(isequal(z.calibration,m.calibration) && isequal(MLSF_predict(z,X),P));
opts=rmfield(opts,'v6Tail');
opts.v6=false;
opts.v5=true;
b=MLSF_train(X,Y,opts);
assert(isequal(b.membership,m.membership) && isequal(m.features,b.features));
fprintf('V6 masked ridge and calibration checks passed.\n');
end
