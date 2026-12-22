function mlsf_revision_tests()
state = rng;
cleanup = onCleanup(@() rng(state));


assoc = [1 0;1 0;0 .5;zeros(5,2)];
strength = [1 .98 .5 .1 .1 .1 .1 .1]';
keep = mlsf_cover_v2(strength,assoc,2,.65);
assert(isequal(find(keep),[1;3]));
keep = mlsf_cover_v2(zeros(6,1),zeros(6,4),2,.65);
assert(isequal(find(keep),[1;2]));
rng(42,'twister');
X = double(rand(100,16)>.65);
Y = [X(:,1:5)';zeros(1,100)];
opts = struct('size',3,'maxFeatureFraction',.25,'seed',3);
a = MLSF_train(X,Y,opts);
opts.coverageWeight = 0;
b = MLSF_train(X,Y,opts);
assert(isequal(a.features,b.features));
assert(isequal(MLSF_predict(a,X),MLSF_predict(b,X)));
opts.coverageWeight = .65;
m = MLSF_train(X,Y,opts);
assert(m.sparsity.budget==4);
for j=1:numel(m.features)
    f = m.features{j};
    assert(numel(f)<=4 && numel(unique(f))==numel(f));
end
assert(isequal(MLSF_predict(m,X,1),MLSF_predict(m,X,32)));
check_ridge_equivalence();
check_solver();
check_compact();
check_budget();
test_tail();
test_v4();
end

function check_ridge_equivalence()
% Replacing an explicit centering or whitening matrix with a Gram
% correction must leave the fitted ridge chain unchanged.
for binary = [false true]
    X = randn(65,15);
    T = randn(17,15);
    if binary
        X = sparse(double(X>1));
        T = sparse(double(T>1));
    end
    Y = double(rand(65,5)>.6);
    before = rng;
    q = mlsf_ridge(full(X),Y,binary,26);
    rng(before);
    r = mlsf_fit_v3(X,Y,binary,26);
    q.labels = (1:5)';
    r.labels = q.labels;
    m.prior = mean(Y,1)';
    m.features = {1:size(X,2)};
    m.groups = {q};
    [a,b] = mlsf_scores(m,T);
    m.groups = {r};
    [c,d] = mlsf_scores(m,T);
    assert(norm(a-c,'fro')<1e-7 && norm(b-d,'fro')<1e-7);
end
end

function check_solver()
% Zero columns on either side of N=D exercise both solve paths.
for n = [42 72]
    X = [randn(n,50)/8 zeros(n,45)];
    Y = double(rand(6,n)>.6);
    groups = [1 1 1 2 2 2]';
    [w,a] = MLSF_LASSO(X,Y,2,groups,.01,1,2000);
    [v,b] = MLSF_LASSO(X,Y,2,groups,.01,1,2000,true);
    assert(a.converged && b.converged && b.usedCache && b.activeDimension==50);
    assert(norm(w-v,'fro')<1e-8 && abs(a.objective-b.objective)<1e-8);
    assert(~any(any(v(51:end,:))));
end
end

function check_compact()
B = dec2bin(0:7)-'0';
X = sparse([repmat(B,10,1),zeros(80,61)]);
Y = full(X(:,1:2)');
m = MLSF_train(X,Y,struct('size',1,'enhance',true));
assert(all(cellfun(@(q) isfield(q,'hinge'),m.groups)));
assert(m.solver.hingeGap<=1e-3 && m.calibration.validationRows==16);
assert(isequal(MLSF_predict(m,X,1),Y));
assert(isequal(MLSF_predict(m,X),MLSF_predict(m,full(X),7)));
end

function check_budget()
for binary = [false true]
    X = randn(107,20);
    if binary, X = double(X>0); end
    X(:,20) = 0;
    Y = [X(:,1:7)'>0; true(1,107); false(1,107)];
    for fraction = [.25 .5]
        options = struct('size',3,'maxFeatureFraction',fraction,'enhance',true);
        before = rng;
        m = MLSF_train(X,Y,options);
        assert(isequal(rng,before));
        [p,s] = MLSF_predict(m,X,17);
        assert(isequal(p,MLSF_predict(m,sparse(X),1)));
        assert(all(p(end-1,:)) && ~any(p(end,:)));
        assert(all(m.sparsity.count<=floor(size(X,2)*fraction)));
        assert(m.solver.inner.converged && m.solver.converged);
        for j=1:numel(m.features)
            f = m.features{j};
            idx = m.groups{j}.labels;
            assert(numel(unique(f))==numel(f) && ~any(f==20));
            T = X+5;
            T(:,f) = X(:,f);
            [~,other] = MLSF_predict(m,T,17);
            assert(isequal(s(idx,:),other(idx,:)));
        end
    end
end
end

function test_tail()
% A common label and a rare label need different thresholds.
m.prior = [.6;.04];
m.nonempty = false;
m.options.classifier = 'ridge';
c = struct('threshold',.4,'mix',0,'exponent',0,'bonus',0,'allowEmpty',true);
S = [.9 .9 .9 .2; .2 .0 .0 .0];
Y = logical([1 1 1 0;1 0 0 0]);
v = mlsf_tail(m,S,S,Y,c);
assert(isequal(mlsf_decide(m,S,v),Y));
assert(isequal(mlsf_tail(m,double(Y),double(Y),Y,c),c));
rng(7,'twister');
X = randn(80,14);
T = X(:,1:8)'>0;
a = MLSF_train(X,T,struct('enhance',true));
b = MLSF_train(X,T,struct('enhance',true,'tailCalibration',true));
assert(isequal(a.calibration,b.calibration) && isequal(a.features,b.features));
% Three constant positives guarantee cardinality above two in every split.
X = double(X>0);
T = [true(3,80); T];
a = MLSF_train(X,T,struct('enhance',true));
b = MLSF_train(X,T,struct('enhance',true,'tailCalibration',true));
assert(isequal(a.features,b.features));
assert(b.options.tailCalibration && b.calibration.validationRows==16);
assert(all(sum(T,1)>=2) && ~any(cellfun(@(q) isfield(q,'hinge'),b.groups)));
assert(isequal(MLSF_predict(b,X,1),MLSF_predict(b,X)));
assert(b.sparsity.maxFraction<=.5);
fprintf('Tail calibration checks passed.\n');
end

function test_v4()
rng(71,'twister');
X = double(rand(96,24)>.5);
Y = [true(2,96); X(:,1:8)'; false(1,96)];
opts = struct('enhance',true,'v4',true,'maxFeatureFraction',.25,'size',5);
before = rng;
model = MLSF_train(X,Y,opts);
assert(isequal(rng,before) && model.options.tailCalibration);
assert(model.sparsity.maxFraction<=.25 && model.calibration.validationRows==19);
opts.v4 = false;
opts.tailCalibration = true;
base = MLSF_train(X,Y,opts);
assert(isequal(base.features,model.features) && isequal(base.membership,model.membership));
[p,s] = MLSF_predict(model,X,31);
assert(all(p(1,:)) && ~any(p(end,:)) && all(isfinite(s(:))));
assert(isequal(p,MLSF_predict(model,sparse(X),1)));
% Exercise the cubic fit and prediction regardless of validation selection.
m = mlsf_cubic_fit(base,sparse(X),double(Y));
m.calibration.cubic = true;
[pa,sa] = MLSF_predict(m,X,17);
[pb,sb] = MLSF_predict(m,sparse(X),1);
assert(isequal(pa,pb) && norm(sa-sb,'fro')<1e-10);
assert(all(all(pa(1:2,:))) && ~any(pa(end,:)));
for j=1:numel(m.groups)
    q = m.groups{j};
    ids = m.features{j};
    T = X;
    T(:,setdiff(1:size(X,2),ids)) = 1-T(:,setdiff(1:size(X,2),ids));
    [~,st] = MLSF_predict(m,T,17);
    assert(isequal(sa(q.labels,:),st(q.labels,:)));
    if isfield(q,'dual')
        G = full(q.examples*q.examples').^3;
        assert(norm((G+.5*eye(size(G)))*q.dual-(Y(q.labels,:)'-q.prior),'fro')<1e-8);
        assert(size(q.examples,2)==numel(ids));
    end
end
% Constant, empty and zero-energy columns cannot create NaN.
Z = mlsf_unit_rows(sparse([0 0;3 4]));
assert(norm(full(Z)-[0 0;.6 .8],'fro')<1e-13);
noCal = MLSF_train(X,Y,struct('enhance',true,'v4',true,'calibrate',false));
assert(~isfield(noCal.calibration,'cubic') && noCal.calibration.validationRows==0);
% A weak sparse score benefits from a prior-scaled alternative that
% deactivates forced positives for rows with no evidence.
m.prior = [.3;.01];
m.nonempty = true;
m.options.classifier = 'ridge';
b = struct('threshold',.5,'exponent',0,'mix',0,'bonus',0,'allowEmpty',true);
S = [.5 .04 .04 .04; 0 .2 .08 .04];
V = logical([0 0 0 0;0 1 0 0]);
c = mlsf_v4_select(m,[],[],[],V,S,b,4096);
assert(isfield(c,'cubic') && ~c.cubic && c.threshold==.25);
fprintf('V4 mask and calibration checks passed.\n');
end
