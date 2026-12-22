function mlsf_text_tests()
% The text option changes the per-group fit but leaves the Lasso input alone.
saved=rng;
cleanup=onCleanup(@() rng(saved));
rng(831,'twister');
X=30*sprand(78,47,.15);
Y=double(rand(11,78)>.63);
o=struct('enhance',true,'v10',true,'rankCalibration',true,'maxFeatureFraction',.25);
a=MLSF_train(X,Y,o);
o.textLinear=true;
m=MLSF_train(X,Y,o);
assert(isequal(a.features,m.features) && isequal(a.membership,m.membership));
[P,S,R]=MLSF_predict(m,X,13);
[Q,T,U]=MLSF_predict(m,full(X),17,'sparse');
assert(isequal(P,full(Q)) && max(abs(S(:)-T(:)))<1e-10 && max(abs(R(:)-U(:)))<1e-10);
assert(all(isfinite(R(:))) && max(m.sparsity.count)<=floor(size(X,2)/4));
% Rescaling a never-selected column must not affect any group's output.
unused=setdiff(1:size(X,2),[m.features{:}]);
XX=X;
XX(:,unused)=5*XX(:,unused);
[~,W]=MLSF_predict(m,XX,13);
assert(isequal(S,W));
for j=1:numel(m.groups)
    g=m.groups{j};
    assert(g.textLinear && ~g.binary);
    V=log1p(full(X(:,m.features{j})));
    assert(abs(g.energy-mean(sum(V.^2,2)))<1e-9);
end
failed=false;
try
    MLSF_predict(m,-X);
catch e
    failed=strcmp(e.identifier,'MLSF:Text');
end
assert(failed);
end
