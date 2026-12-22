function mlsf_v5_tests()
% Count-based selection must match explicit enumeration, even for ties.
before=rng;
guard=onCleanup(@() rng(before));
rng(923,'twister');
m.options.classifier='ridge';
m.support=[];
L=41;
n=103;
Y=rand(L,n)<.075;
m.prior=rand(L,1)*.12;
m.prior(1)=0;
a=randn(L,n)*.16;
b=randn(L,n)*.29;
m.nonempty=true;
same_rule(m,a,b,Y);
m.nonempty=false;
m.prior(end)=1;
m.sets=sparse(Y(:,1:9)');
m.support=log((2:10)');
same_rule(m,a,b,Y);
m.prior(:)=.08;
m.nonempty=true;
m.support=[];
% Empty threshold bins exercise the forced-label update. Then no example
% needs the update and the first candidate must win a complete tie.
same_rule(m,zeros(L,n),zeros(L,n),Y);
same_rule(m,ones(L,n),ones(L,n),Y);
% Include all grid thresholds as exactly representable comparisons.
v=[.4 .5 .32 .28 .26 .21 .17 .135 .10 .075 .05];
t=reshape(v(mod(1:L*n,numel(v))+1),L,n);
same_rule(m,t,t,Y);
% A single label is a row vector. An all-negative target has zero F1.
m.prior=0;
m.nonempty=false;
same_rule(m,ones(1,4096),zeros(1,4096),false(1,4096));
m.prior=1;
m.nonempty=true;
same_rule(m,ones(1,4096),zeros(1,4096),true(1,4096));
% Verify the final partial Gram tile, sparse cubic kernel and budgets.
X=sparse(double(rand(157,259)<.075));
A=mlsf_unit_rows(X);
G=mlsf_gram(A,true);
assert(norm(G-full(A'*A),'fro')<1e-10 && norm(G-G','fro')<1e-10);
Y=logical(full(X(:,1:9))');
o=struct('enhance',true,'v4',true,'seed',93,'size',4,'maxFeatureFraction',.25);
old=MLSF_train(X,Y,o);
o.v5=true;
new=MLSF_train(X,Y,o);
assert(isequal(old.features,new.features) && isequal(old.membership,new.membership));
assert(isequal(old.calibration,new.calibration));
assert(new.sparsity.maxFraction<=.25);
o.v4=false;
other=MLSF_train(X,Y,o);
assert(isequal(other,new));
assert(isequal(MLSF_predict(old,X),MLSF_predict(new,X,73)));
old=mlsf_cubic_fit(old,X,double(Y));
new=mlsf_cubic_fit(new,X,double(Y));
old.calibration.cubic=true;
new.calibration.cubic=true;
[p,s]=MLSF_predict(old,X);
[q,t]=MLSF_predict(new,X);
assert(isequal(p,q) && max(abs(s(:)-t(:)))<1e-10);
assert(isequal(p,MLSF_predict(new,X,11)));
[compact,sc]=MLSF_predict(new,X,11,'sparse');
assert(issparse(compact) && isequal(full(compact),p));
assert(~issparse(sc) && max(abs(sc(:)-s(:)))<1e-10);
fprintf('V5 cumulative calibration and tiled Gram checks passed.\n');
end

function same_rule(m,a,b,Y)
v=mlsf_rule_v3(m,a,b,Y);
w=mlsf_rule_v5(m,a,b,Y);
assert(isequal(v,w));
end
