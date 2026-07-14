# App Streamlit — Predição de adesão

Protótipo em português que estima a percentagem de sessões completadas e classifica a adesão como baixa, moderada ou alta. A predição utiliza obrigatoriamente as 17 variáveis correspondentes a todos os testes funcionais, às três condições TUG, ao Stroop e ao SDNN antes, durante e após a tarefa.

Desenvolvido pelo **Prof. Dr. Francisco Hermosilla**.

## Executar localmente

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
streamlit run app.py
```

O navegador abrirá normalmente em `http://localhost:8501`.

## Importante

Os 800 participantes são inteiramente sintéticos. As relações entre os testes e a adesão foram programadas apenas para demonstrar o fluxo técnico. Antes do uso científico, substitua os dados sintéticos pelos dados reais, defina previamente como a adesão será calculada e realize validação interna e externa.
