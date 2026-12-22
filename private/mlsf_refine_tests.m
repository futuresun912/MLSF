function mlsf_refine_tests()
% Verify the two blocked multiplication orders on zero and tied rows.
old=rng;
cleanup=onCleanup(@() rng(old));
rng(182,'twister');
m=struct('membership',[1;2;1;3],'features',{{[2 6 8 9],[1 3 5 6],[]}});
X=sprand(90,10,.28);
T=sprand(550,10,.17);
T(1,:)=0;
S=rand(4,550);
Y=rand(4,90)>.48;
A=MLSF_refine(m,X,Y,T,S);
B=MLSF_refine(m,X,Y,T,S,'compact');
assert(max(abs(A(:)-B(:)))<1e-12 && isequal(A(4,:),S(4,:)));
assert(isequal(A(:,1),S(:,1)));
assert(isequal(size(MLSF_refine(m,X,Y,T([],:),S(:,[]),'compact')),[4 0]));
for mode={'compact','standard'}
    x=sparse(ones(70,1)); t=sparse([0;1]);
    y=[zeros(1,30) ones(1,40)];
    out=MLSF_refine(struct('membership',1,'features',{{1}}),x,y,t,[0 0],mode{1});
    assert(max(abs(out-[0 .4*2/32]))<1e-12);
end
fprintf('Masked neighbor selection, compact inference and boundary ties passed.\n');
end
