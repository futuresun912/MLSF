function mlsf_v9_tests()
% Test paired holdout adjustments and V9 inference shortcuts.
m.options.classifier='ridge';
m.support=[];
m.nonempty=false;
m.prior=[.3;.1;0;1];
base=struct('threshold',.5,'exponent',0,'mix',.35,'bonus',0);
Y=false(4,24);
Y(1,1:6)=true;
Y(2,1:8)=true;
Y(4,:)=true;
S=zeros(size(Y));
S(1,1:6)=.75;
S(1,7:15)=.56;
S(2,1:4)=[.49 .48 .47 .36];
S(3,:)=.52;
[a,v,count]=mlsf_calibrate_v8(m,S,Y,base);
assert(a.labelScale(2)<1 && ~isempty(v));
b=mlsf_calibrate_v9(m,S,Y,a,v,count);
assert(isequal(b.v9Scale,[1.2;1;1;1]) && isequal(a.labelScale,b.labelScale));
P=mlsf_decide(m,S,b);
assert(isequal(P(1,:),Y(1,:)) && nnz(P(2,:))==3 && ~any(P(3,:)) && all(P(4,:)));
assert(isequal(b,mlsf_calibrate_v9(m,S,Y,a,[],count)));
% Removing predictions would improve Hamming and F1, but would turn one
% exact example into an error. The joint check must reject the proposal.
Y(2,:)=~Y(1,:);
S(1,6:end)=.52;
S(2,:)=0;
[a,v,count]=mlsf_calibrate_v8(m,S,Y,base);
trial=a;
trial.v9Scale=[1.1;1;1;1];
old=mlsf_calibration_metrics(mlsf_decide(m,S,a),Y,sum(Y,2));
new=mlsf_calibration_metrics(mlsf_decide(m,S,trial),Y,sum(Y,2));
assert(new(1)<old(1) && new(2)<old(2) && all(new(3:4)>old(3:4)));
assert(isequal(mlsf_calibrate_v9(m,S,Y,a,v,count),a));
base.directV6=true;
[a,v,count]=mlsf_calibrate_v8(m,S,Y,base);
assert(isempty(count) && isequal(mlsf_calibrate_v9(m,S,Y,a,v,count),base));

state=rng;
restore=onCleanup(@() rng(state));
rng(1,'twister');
X=randn(96,24);
T=rand(14,96)<.25;
for cap=[.25 .5]
    opts=struct('enhance',true,'maxFeatureFraction',cap,'v8',true);
    a=MLSF_train(X,T,opts);
    opts=rmfield(opts,'v8');
    opts.v9=true;
    before=rng;
    b=MLSF_train(X,T,opts);
    assert(isequal(before,rng) && b.options.v8 && ~b.options.v6Tail && b.options.conditionalRank);
    assert(isequal(a.features,b.features) && isequal(a.groups,b.groups));
    assert(isequal(a.solver,b.solver) && b.sparsity.maxFraction<=cap);
    [~,v]=MLSF_predict(a,X);
    [p,w]=MLSF_predict(b,X);
    assert(isequal(v,w) && isequal(p,full(MLSF_predict(b,X,17,'sparse'))));
    % Compare the direct path against the full chain calculation, with
    % identical thresholding, set support and prediction batch size.
    b.calibration.mix=0;
    [p,v]=MLSF_predict(b,X,13);
    b.options.v9=false;
    [q,w]=MLSF_predict(b,X,13);
    assert(isequal(p,q) && isequal(v,w));
end
opts.calibrate=false;
b=MLSF_train(X,T,opts);
assert(~isfield(b.calibration,'v9Scale') && ~isfield(b,'sets'));
fprintf('V9 threshold, joint guard, masks and zero-mixture checks passed.\n');
end
