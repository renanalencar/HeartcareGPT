# Reprodução do pipeline HeartAgent (Heartcare-400K)

Artigo: Xie et al., *HeartcareGPT: A Unified Multimodal ECG Suite for Dual Signal–Image Modeling and Understanding* (arXiv 2506.05831v4), Apêndice A.

---

## 1. Objetivo

- Reproduzir o motor de dados HeartAgent, que constrói o Heartcare-400K.
- Escopo: somente a metade PTB-XL. Os 12.170 laudos hospitalares em PDF não estão disponíveis.
- Fora de escopo: comparação com outros modelos.

---

## 2. O que o artigo descreve

- **Conversor:** PDF → texto estruturado (diagnóstico, onda, ritmo, demográficos).
- **Otimizador:** reamostragem para 250 Hz, filtragem de ruído e seleção de qualidade.
- **Gerador de imagens:** renderiza o sinal limpo de 12 derivações como PNG.
- **Construtor de QA:** GPT-4 gera perguntas e respostas a partir dos rótulos estruturados.

---

## 3. Dados disponíveis localmente

- PTB-XL: 21.799 registros de 12 derivações, 500 Hz, 10 s.
- `scp_statements.csv`: mapeamento dos códigos SCP-ECG para descrições e categorias.
- `records250.npy`: sinais já limpos a 250 Hz, formato (21.799, 12, 2.500).

---

## 4. Implementação

Arquivo: `utils/heartagent.py`, com prompts copiados literalmente de `process/generate_prompt.ipynb` em `utils/heartagent_prompts.py`.

- `structure`: converte os códigos SCP em mapas de probabilidade por categoria.
- `images`: renderiza as 12 derivações em grade 6×2, com a mesma ordem de `split_12leads`.
- `qa --dry-run`: estima chamadas e custo.
- `qa`: chamadas ao GPT-4o, com cache por registro e validação de formato.

---

## 5. Decisões de projeto

- Identificação por `ecg_id`, com a posição da linha em `records250` guardada explicitamente.
- Divisão por `strat_fold` do PTB-XL: folds 1–8 treino, 9 validação, 10 teste. A divisão é por paciente.
- Nomes de arquivo `ptbxl_img/<id com 5 dígitos>.png`, compatíveis com `IMAGE_ROOT` do notebook de treino.

---

## 6. Resultados até agora

- Conversor: 21.799 registros estruturados.
  - Com diagnóstico: 21.375. Com forma de onda: 3.492. Com ritmo: 443.
  - Divisão: treino 17.418, validação 2.183, teste 2.198.
- Imagens: renderização em andamento, 5.349 de 21.799 no momento desta apresentação.
- Validação dos QA: testada offline com respostas sintéticas.

---

## 7. Achados que mudam o treino

- **Rótulos QA existentes não batem com os sinais.** Nenhum mapeamento testado (ecg_id, linha, ou deslocamento constante) supera o acaso (cerca de 7%).
- **Índice do treinamento.** O notebook usa `int(nome) - 1` como linha do sinal. Como os `ecg_id` têm lacunas (21.799 linhas, id máximo 21.837), isso aponta para o registro errado. Exemplo: `ecg_id` 4333 está na linha 4313.
- **Vazamento de validação.** Na divisão antiga, 83% dos registros de validação aparecem também no treino. As métricas antigas de validação são infladas.

---

## 8. Custo e pendências

- Estimativa de QA: 87.196 chamadas ao GPT-4o, cerca de US$ 644 a preço de lista (estimativa por tamanho de texto; o custo real aparece após uma execução com `--limit`).
- Pendências:
  1. Chave `OPENAI_API_KEY` no `.env`, que ainda não existe.
  2. Autorização para o gasto estimado.
  3. Conclusão da renderização das imagens.
  4. Corrigir o índice do notebook de treino para usar `row`.

---

## 9. Próximos passos

1. Concluir as imagens e conferir uma amostra visual.
2. Rodar `qa --limit 20` e medir o custo real.
3. Após aprovação, rodar o QA completo.
4. Refazer o treino com a divisão por paciente e o índice corrigido.
5. Avaliar com as métricas do artigo que não dependem de Heartcare-Bench.

---

## 10. Perguntas para decidir

- Autoriza o gasto de cerca de US$ 644 no QA completo, ou prefere começar com `--limit`?
- Usa a API em lote (Batch), que costuma custar metade, em vez de chamadas síncronas?
