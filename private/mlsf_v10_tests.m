function mlsf_v10_tests()
% Verify cached counts, primal and dual ADMM, group masks and predictions.
state = rng;
restore = onCleanup(@() rng(state));
rng(10,'twister');
n = 220;
Y = double(rand(9,n)<.25);
Y(1,:) = 0;
Y(end,:) = 1;
for density = [.04 .08]
    X = sparse(double(rand(n,144)<density));
    X(:,end) = 0;
    [m,joint] = MLSF_META(X,sparse(Y),.8,.01,3);
    assert(isequal(joint,full(Y*X)));
    assert(isequal(m,MLSF_META(X,Y,.8,.01,3)));
    assert(isequal(mlsf_gram_v7(X),full(X'*X)));
    [~,empty] = MLSF_META(X,Y,1,.01,3);
    assert(isempty(empty));
    [~,empty] = MLSF_META(X,Y,.8,.01,1);
    assert(isempty(empty));
    for rows = [50 n]
        args = {X(1:rows,:),Y(:,1:rows),3,m,.01,1,250,false,false};
        [a,old,u] = MLSF_LASSO(args{:});
        [b,new,v] = MLSF_LASSO(args{:},true);
        assert(old.iterations==new.iterations && old.converged==new.converged);
        assert(norm(a-b,'fro')<1e-10 && abs(old.objective-new.objective)<1e-10);
        assert(isequal(size(u),size(v)) && norm(u-v,'fro')<1e-10);
    end
    for cap = [.25 .5]
        opts = struct('enhance',true,'size',3,'maxFeatureFraction',cap,'v9',true);
        a = MLSF_train(X,Y,opts);
        opts = rmfield(opts,'v9');
        opts.v10 = true;
        before = rng;
        b = MLSF_train(X,Y,opts);
        assert(isequal(before,rng) && b.options.v9 && b.options.conditionalRank);
        assert(isequal(a.features,b.features) && isequal(a.membership,b.membership));
        assert(isequal(a.sparsity,b.sparsity) && b.sparsity.maxFraction<=cap);
        assert(a.solver.iterations==b.solver.iterations);
        T = sparse(double(rand(41,size(X,2))<density));
        [p,s] = MLSF_predict(a,T);
        [q,t] = MLSF_predict(b,T);
        assert(isequal(p,q) && max(abs(s(:)-t(:)))<1e-10);
    end
end
fprintf('V10 sparse products, grouping, ADMM and prediction checks passed.\n');
end
