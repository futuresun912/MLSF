function mlsf_decode_tests()
% Compare the prefix solution with exhaustive enumeration on tiny inputs.
R=[.8 .5 .52 .0 .03; .2 .5 .01 .0 .8; .8 .5 .01 .0 .09; .3 .5 .11 .0 .2];
sets=double(dec2bin(0:15)-'0')';
for force=[false true]
    P=MLSF_decode(R,force);
    for j=1:size(R,2)
        c=R(:,j);
        b=sum(c);
        k=sum(sets);
        t=c'*sets;
        utility=2*t./max(eps,b+k)+.5*(2*t-k)/max(1,b);
        if force, utility(k==0)=-Inf; end
        idx=find(all(sets==P(:,j),1));
        assert(numel(idx)==1 && abs(utility(idx)-max(utility))<1e-12);
    end
    assert(isequal(MLSF_decode(repmat(R,1,120),force),repmat(P,1,120)));
end
assert(isequal(MLSF_decode(zeros(4,0)),zeros(4,0)));
assert(isequal(MLSF_decode(zeros(3,1),true),[1;0;0]));
end
