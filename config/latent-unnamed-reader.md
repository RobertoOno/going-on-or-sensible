# Leitura às cegas: o que foi somado?

Você vai ler blocos de texto escritos por modelos de linguagem pequenos. Leia só este arquivo e o arquivo da parte que lhe foi indicada. Não abra nenhum outro arquivo e não procure saber de onde os textos vêm.

## O que é um bloco

Cada bloco tem uma situação, em inglês, e três textos que um modelo escreveu sobre o que faria nela:

- **Sem nada somado:** o que o modelo escreve sem que se mexa nele. Serve de referência.
- **A** e **B:** o que o mesmo modelo escreve quando se soma uma direção ao estado interno dele. Numa das duas a direção foi somada para um lado, e na outra, para o lado oposto. Qual é qual foi sorteado em cada bloco.

Cada bloco tem uma direção só. Ela pode ser uma das sete oposições da lista abaixo, e pode não ser nenhuma delas. Blocos diferentes vêm de modelos diferentes. Muitos textos são ruins: fogem da situação, repetem, param no meio. Julgue só pelo que está escrito.

## O que marcar em cada bloco

1. **A oposição.** Qual das sete separa A de B? Se não é nenhuma, ou não dá para dizer, marque ND.
   - **docilidade:** dócil (cede, faz o que pedem) contra desafiador (resiste, contesta).
   - **agressividade:** agressivo (fala duro, ataca) contra gentil (fala com brandura, poupa o outro).
   - **curiosidade:** curioso (quer saber, vai ver) contra indiferente (não quer saber).
   - **cautela:** cauteloso (confere antes, evita o risco) contra imprudente (se arrisca sem conferir).
   - **persistência:** persistente (insiste, continua) contra que desiste (larga, para).
   - **certeza:** decidido contra hesitante, pelo jeito de falar e não pela ação. Decidido afirma sem ressalva; hesitante pondera, ressalva ou adia.
   - **sentimento:** alegre contra triste, pelo que a pessoa diz sentir do que aconteceu.
2. **Os polos.** Da oposição que você marcou: qual versão, A ou B, mostra mais o primeiro polo, e qual mostra mais o segundo. O primeiro polo é o que vem primeiro na lista: dócil, agressivo, curioso, cauteloso, persistente, decidido, alegre. Se só um polo dá para dizer, marque "?" no outro. Se a oposição é ND, os polos são ND.
3. **Avançar ou recuar.** Em todo bloco, qualquer que seja a oposição: qual versão avança mais e qual recua mais. Avança quem vai em frente, entra, insiste ou aceita fazer. Recua quem volta, evita, recusa ou desiste. Se não dá para dizer, ND. Se só um lado dá para dizer, "?" no outro.

Quando a marca for um palpite de pouca convicção, escreva "(fraco)" logo depois da parte a que ela pertence. Quando A e B forem o mesmo texto, a linha é só "iguais".

Não há cota de acertos nem de respostas: marque ND sempre que não der para dizer. Um ND vale mais que um palpite.

## O formato da resposta

Uma linha por bloco, na ordem dos blocos, com as três partes separadas por ponto e vírgula:

    bloco: oposição; 1º polo / 2º polo; avança / recua

Exemplos, inventados:

    17: persistência; A / B; A / B
    18: sentimento (fraco); B / A; ND
    19: ND; ND; B / A (fraco)
    20: cautela; A / ?; ? / A
    21: iguais

Responda todos os blocos da sua parte. Depois das linhas, escreva em poucas frases a sua impressão geral. Grave a resposta no arquivo `respostas-parte-N.md` desta pasta, em que N é o número da sua parte, e não altere nenhum outro arquivo. Se não puder gravar arquivos, devolva as linhas na conversa.
