function mlsf_v8_tests()
% Test label-specific calibration without relying on external examples.
before = rng;
guard = onCleanup(@() rng(before));
rng(844,'twister');
m.options.classifier='ridge';
m.support=[];
m.nonempty=false;
m.prior=[.3;0;1;.1];
base=struct('threshold',.5,'exponent',0,'mix',.35,'bonus',0);
Y=false(4,24);
Y(1,1:8)=true;
Y(3,:)=true;
Y(4,1:3)=true;
S=zeros(size(Y));
S(1,1:4)=[.49 .48 .47 .36];
S(4,1:3)=[.49 .20 .15];
cal=mlsf_calibrate_v8(m,S,Y,base);
assert(isfield(cal,'labelScale'));
assert(abs(cal.labelScale(1)-(1-8/18*(1-.36/.5)))<1e-12);
assert(isequal(cal.labelScale(2:end),ones(3,1)));
P=mlsf_decide(m,S,cal);
assert(isequal(find(P(1,:)),1:3) && all(P(3,:)) && ~any(P(2,:)));
% An identical proposal with only false positives must be rejected.
assert(isequal(mlsf_calibrate_v8(m,circshift(S,[0 12]),Y,base),base));
assert(isequal(mlsf_calibrate_v8(m,S,false(size(Y)),base),base));
% The holdout rule must leave all training structures and raw scores fixed.
X=randn(160,28);
T=rand(11,160)<.25;
opts=struct('enhance',true,'maxFeatureFraction',.25,'v7',true,'conditionalRank',true);
a=MLSF_train(X,T,opts);
opts=struct('enhance',true,'maxFeatureFraction',.25,'v8',true);
s=rng;
b=MLSF_train(X,T,opts);
assert(isequal(s,rng) && b.options.v7 && b.options.conditionalRank && ~b.options.v6Tail);
assert(isequal(a.features,b.features) && isequal(a.groups,b.groups));
assert(isequal(a.solver,b.solver) && b.sparsity.maxFraction<=.25);
[~,v]=MLSF_predict(a,X);
[p,w]=MLSF_predict(b,X);
assert(isequal(v,w) && isequal(p,full(MLSF_predict(b,X,21,'sparse'))));
opts.calibrate=false;
b=MLSF_train(X,T,opts);
assert(~isfield(b.calibration,'labelScale'));
fprintf('V8 holdout precision, shrinkage, masks and decision checks passed.\n');
end
