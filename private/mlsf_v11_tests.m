function mlsf_v11_tests()
% Verify held-out decisions and direct-feature restrictions independently.
state=rng;
cleanup=onCleanup(@() rng(state));
rng(223,'twister');
X=sparse(double(rand(520,100)<.074));
Y=full(X(:,1:40))';
Y(1,:)=0;
o=struct('v11',true,'enhance',true,'maxFeatureFraction',.25);
before=rng;
m=MLSF_train(X,Y,o);
assert(isequal(before,rng) && m.options.v10 && m.options.rankCalibration);
d=m.decision;
assert(ismember(d.mix,[0 1/3 2/3]) && ismember(d.weight,[.5 1 1.5 2]));
assert(d.validationRows==104 && all(m.sparsity.count<=25));
Q=X(1:30,:);
[P,S,R]=MLSF_predict(m,Q,4);
[U,V,W]=MLSF_predict(MLSF_pack(m),Q,9,'sparse');
assert(isequal(P,full(U)) && max(abs(S(:)-V(:)))<1e-10 && max(abs(R(:)-W(:)))<1e-10);
assert(all(R(1,:)==0) && isequal(MLSF_decode(R,m),MLSF_decode(R,d.force,d.weight)));
[~,~,Z]=MLSF_predict(m,X([],:));
assert(isequal(size(MLSF_decode(Z,m)),[40 0]));
h=mlsf_evidence_v11(m,X,Y);
Z=mlsf_logit_v11(m,h,Q);
for j=1:numel(m.groups)
    f=m.features{j};
    A=X(:,f);
    B=full(Q(:,f));
    for k=m.groups{j}.labels(:)'
        yes=logical(Y(k,:));
        a=sqrt(size(X,1));
        prior=a*(full(sum(A,1))+.5)/(size(X,1)+1);
        p=(full(sum(A(yes,:),1))+prior)/(nnz(yes)+a);
        q=(full(sum(A(~yes,:),1))+prior)/(nnz(~yes)+a);
        u=.7*(B*log(p./q)' + (1-B)*log((1-p)./(1-q))');
        u=u+log((nnz(yes)+.5)/(nnz(~yes)+.5));
        assert(max(abs(u-Z(k,:)'))<1e-9);
    end
end
o.rankCalibration=false;
b=MLSF_train(X,Y,o);
[J,H,K]=MLSF_predict(b,Q);
assert(isequal(J,P) && max(abs(H(:)-S(:)))<1e-10 && isequal(H,K));
assert(~isfield(b,'decision') && ~isfield(b,'ranking'));
failed=false;
try
    MLSF_decode(R,b);
catch e
    failed=strcmp(e.identifier,'MLSF:Decoder');
end
assert(failed);
A=30*sprand(82,52,.14);
o.textLinear=true;
o.rankCalibration=true;
c=MLSF_train(A,Y(1:11,1:82),o);
for j=1:numel(c.groups)
    assert(c.groups{j}.textRoot);
    E=.1*mean(full(sum(A(:,c.features{j}),2)));
    assert(abs(E-c.groups{j}.energy)<1e-10);
end
[~,B,C]=MLSF_predict(c,A,8);
[~,D,F]=MLSF_predict(c,full(A),23);
assert(max(abs(B(:)-D(:)))<1e-10 && max(abs(C(:)-F(:)))<1e-10);
fprintf('V11 masked evidence, holdout, decoding, pack and text checks passed.\n');
end
