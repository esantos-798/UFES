function [dados] = dadosdadmotor(I)

    ra=2/I;
    la=0.01*I;
    fcem=0.5*I; %(fcem)
    jm=2*I; %(inercia motor+carga)
    km=2/I; %(cte da mola)
    b=0.1*I; %(atrito)
dados=[ra;la;fcem; jm; km;b];% resistência armadura, indutancia armadura, fcem, cte da mola, inercia, atrito