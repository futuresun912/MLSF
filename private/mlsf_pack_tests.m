function mlsf_pack_tests()
% Exercise sparse binary caching across batches and fallback paths.
state=rng;
guard=onCleanup(@() rng(state));
rng(1,'twister');
X=double(rand(128,8)<.25);
Y=double(X(:,1:8)'>0);
opts=struct('enhance',true,'v9',true,'size',3,'maxFeatureFraction',.25);
for cap=[.25 .5]
    opts.maxFeatureFraction=cap;
    m=MLSF_train(sparse(X),Y,opts);
    assert(~issparse(m.nonempty));
    p=MLSF_pack(m);
    assert(~issparse(p.nonempty));
    assert(isequal(m,rmfield(p,'packed')) && isequal(p,MLSF_pack(p)));
    for j=1:numel(m.groups)
        assert(isequal(find(p.packed.mask(j,:)),m.features{j}));
    end
    Z=sparse([X(1:26,:);zeros(1,8)]);
    for mix=[0 .35 1]
        m.calibration.mix=mix;
        p.calibration.mix=mix;
        for batch=[1 11 64]
            compare(m,p,Z,batch,'dense');
            compare(m,p,logical(Z),batch,'sparse');
        end
    end
    compare(m,p,full(Z),7,'dense');
    compare(m,p,Z*.5,7,'sparse');
    compare(m,p,sparse(0,8),7,'sparse');
    compare(m,p,sparse(7,8),7,'dense');
    % Exercise the sparse diagonal implementation even in Octave.
    compare(m,p,repmat(Z,156,1),5000,'dense');
end
opts.v9=false;
opts.v8=true;
m=MLSF_train(sparse(X),Y,opts);
m.options=rmfield(m.options,'v9');
compare(m,MLSF_pack(m),Z,9,'dense');
check_projection(X,Y,Z);
% Reject incompatible models before creating a partial cache.
bad=m;
bad.options.v9=false;
bad.options.v8=false;
expect_rejection(bad);
bad=m;
bad.groups{1}.binary=false;
expect_rejection(bad);
bad=m;
bad.groups{1}=struct('hinge',{{}});
expect_rejection(bad);
expect_rejection(struct());
fprintf('V9/V11 packing, masked evidence, batch and unsupported-model checks passed.\n');
end

function check_projection(X,Y,Z)
opts=struct('enhance',true,'v11',true,'size',3,'maxFeatureFraction',.25);
m=MLSF_train(sparse(X),Y,opts);
% Exercise the cache even when this small holdout selected zero evidence.
m.evidence=mlsf_evidence_v11(m,sparse(X),Y);
m.decision.mix=1/3;
p=MLSF_pack(m);
assert(isequal(p,MLSF_pack(p)));
for j=1:numel(m.groups)
    rows=m.groups{j}.labels;
    mask=m.features{j};
    A=p.packed.evidence(rows,:);
    assert(isequal(A(:,mask),m.evidence.coef{j}') && nnz(A)==nnz(A(:,mask)));
end
q=p;
q.packed=rmfield(q.packed,'evidence');
for sample={Z,logical(Z),sparse(7,size(X,2)),full(Z),Z*.5}
    [a,s,r]=MLSF_predict(q,sample{1},5);
    [b,t,u]=MLSF_predict(p,sample{1},5);
    assert(isequal(a,b) && isequal(s,t) && max(abs(r(:)-u(:)))<1e-12);
    assert(isequal(MLSF_decode(r,m),MLSF_decode(u,m)));
end
% A large feature dimension must not allocate a dense label projection.
m.dimension=floor(2^22/numel(m.prior))+1;
wide=MLSF_pack(m);
assert(~isfield(wide.packed,'evidence'));
end

function compare(m,p,X,n,format)
[a,s]=MLSF_predict(m,X,n,format);
[b,t]=MLSF_predict(p,X,n,format);
assert(isequal(a,b) && issparse(a)==issparse(b));
assert(isequal(size(s),size(t)) && all(abs(s(:)-t(:))<=64*eps(max(1,abs(s(:))))));
end

function expect_rejection(m)
try
    MLSF_pack(m);
catch err
    assert(strcmp(err.identifier,'MLSF:Pack'));
    return
end
error('MLSF:Test','Incompatible model was packed.');
end
