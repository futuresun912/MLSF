function mlsf_v7_tests()
% Numerical and mask checks for both V7 presets.
state = rng;
guard = onCleanup(@() rng(state));
rng(720,'twister');

% A partially populated final tile, column permutations and sparse tails.
for density=[.015 .04 .13]
    X = sprand(175,241,density);
    X(:,11)=0;
    A = mlsf_gram_v7(X);
    B = full(X'*X);
    assert(norm(A-B,'fro')<1e-11*max(1,norm(B,'fro')));
    assert(~issparse(A) && norm(A-A','fro')<1e-10);
end
Z=randn(19,7);
assert(norm(mlsf_kernel(Z,Z)-mlsf_kernel(Z,Z,true),'fro')<1e-12);

% Exercise the large-design branch with an incomplete final row block.
Z=randn(2063,9);
B=randn(256,9);
base=mlsf_kernel(Z,B);
assert(norm(mlsf_kernel(Z,B,true)-base,'fro')<1e-11*max(1,norm(base,'fro')));

% A sparse positive-positive rank-one update includes constant labels.
X = sparse(double(rand(55,16)<.2));
Y = [double(rand(55,4)<.15) zeros(55,1) ones(55,1)];
s = rng;
a = mlsf_hinge_v3(X,Y);
rng(s);
b = mlsf_hinge_v3(X,Y,true);
assert(isequal(a,b));

% Conditional ranks use one solve per design, with removed columns
% restored to zero. Compare to a separate, full-width ridge system.
X = randn(96,32);
X(:,[3 24]) = 0;
Y = [rand(7,96)<.36;true(1,96);false(1,96)];
ids = [1 1 1 2 2 2 3 3 3]';
rho = 1.25;
args = {X,Y,3,ids,.01,rho,250,true,true};
[V,s] = MLSF_LASSO(args{:});
[W,t,J] = MLSF_LASSO(args{:});
assert(isequal(V,W) && isequal(s,t));
T=double(Y');
T=T-mean(T,1);
H = (X'*X+rho*eye(size(X,2)))\(X'*T);
expected = abs(H)./max(1,sqrt(sum(T.^2,1)));
assert(norm(J-expected,'fro')<1e-10 && ~any(any(J([3 24],:))));
[~,~,Jwide] = MLSF_LASSO(X(1:20,:),Y(:,1:20),3,ids,.01,rho,250,true,true);
assert(isempty(Jwide));

% The fast configuration keeps the support and calibration of V6
% without the optional prevalence proposal. Both variants obey the cap.
opts = struct('enhance',true,'v6',true,'v6Tail',false,'size',3, ...
              'maxFeatureFraction',.25,'kernelLimit',20);
ref = MLSF_train(X,Y,opts);
opts = rmfield(opts,{'v6','v6Tail'});
opts.v7 = true;
fast = MLSF_train(X,Y,opts);
assert(fast.options.v6 && ~fast.options.v6Tail && ~fast.options.conditionalRank);
assert(isequal(ref.membership,fast.membership) && isequal(ref.features,fast.features));
assert(isequal(ref.calibration,fast.calibration));
[p,a] = MLSF_predict(ref,X);
[q,b] = MLSF_predict(fast,X,23,'sparse');
assert(isequal(p,full(q)) && max(abs(a(:)-b(:)))<1e-8);

opts.conditionalRank=true;
ranked=MLSF_train(X,Y,opts);
assert(isequal(ranked.membership,fast.membership));
assert(isequal(ranked.solver,fast.solver));
assert(isequal(ranked.sparsity.count,fast.sparsity.count));
assert(max(ranked.sparsity.count)<=8);
[V,~,J]=MLSF_LASSO(X,Y,3,ranked.membership,.01,1,2000,true,true);
for k=1:3
    f=find(V(:,k)~=0 & std(X,1,1)'>0);
    labels=ranked.groups{k}.labels;
    U=double(Y(labels,:)');
    D=X(:,f)-mean(X(:,f),1);
    U=U-mean(U,1);
    scale=sqrt(sum(D.^2,1))';
    a=scale.*abs(V(f,k));
    b=scale.*sqrt(sum(J(f,labels).^2,2));
    c=abs(D'*U)./scale./max(1,sqrt(sum(U.^2,1)));
    score=a/max(max(a),eps)+2*max(c,[],2)+b/max(max(b),eps);
    [~,order]=sort(score,'descend');
    keep=sort(f(order(1:min(8,numel(f)))));
    assert(isequal(keep(:)',ranked.features{k}));
end
[p,a]=MLSF_predict(ranked,X);
[q,b]=MLSF_predict(ranked,X,13,'sparse');
assert(isequal(p,full(q)) && max(abs(a(:)-b(:)))<1e-8);
fprintf('V7 Gram, kernel, hinge, original masks and conditional ranking passed.\n');
end
