# Identificação ArcFace — inscrição e teste

`ai_model.py`: extrai embeddings faciais ArcFace 512-D usando InsightFace buffalo_l. `manage.py`: inscreve voluntários a partir de imagens da pasta `staging/`, cria templates em `embeddings/`, permite identificação e rejeição de desconhecidos. `test_gallery.py` faz testes unitários sem reconhecimento real em imagens.

No PowerShell dentro desta pasta:

```powershell
python -m unittest test_gallery.py -v
```

Para **inscrever pessoas para a webcam**, usa preferencialmente `../05_webcam/gallery_cli.py`; lê/escreve em `../galeria_privada/embeddings`. A galeria original está num ZIP privado separado, não no ZIP principal.

Os dados de identificação não devem ser incluídos num repositório público. A seleção do limiar de aceitação (ex.: 0.5 para demonstração) precisa de validação com pares genuínos e impostores independentes; este código não afirma fazer essa calibração.
