function h = mlsf_evidence_v11(m,X,Y)
%MLSF_EVIDENCE_V11 Bernoulli likelihood ratios on the existing direct masks.
% Both class rates shrink to the same background rate. This bounds the
% influence of columns absent from a small positive class. Store no rows.
[n,d]=size(X);
L=size(Y,1);
background=(full(sum(X,1))+.5)/(n+1);
h.bias=zeros(L,1);
h.coef=cell(size(m.groups));
alpha=sqrt(n);
for j=1:numel(m.groups)
    labels=m.groups{j}.labels;
    f=m.features{j};
    if isempty(f), continue; end
    assert(all(f<=d));
    M=X(:,f);
    count=full(Y(labels,:)*M);
    pos=sum(Y(labels,:),2);
    pseudo=alpha*background(f);
    a=(count+pseudo)./(pos+alpha);
    b=(full(sum(M,1))-count+pseudo)./(n-pos+alpha);
    neg=log1p(-a)-log1p(-b);
    h.coef{j}=(log(a)-log(b)-neg)';
    h.bias(labels)=sum(neg,2)+log((pos+.5)./(n-pos+.5))/.7;
end
end
