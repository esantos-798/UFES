clear all
ID=5 ;% número do aluno
% Seqüência binária aleatória
delta=1; %período de amostragem
tf=100; % tempo final
t=[0:delta:tf];sna=rand(size(t));l=0;
while l==0
    alfa=0.5;
    if alfa<=1
        if alfa>=0
            l=1;
        end
    end
    if l==0
        disp('Alfa deve estar entre 0 e 1');
    end
end
for i=1:length(t),
    if sna(i)<=alfa,sbpa(i)=-1;
    else sbpa(i)=1;
    end
end
plot(t,sbpa);
