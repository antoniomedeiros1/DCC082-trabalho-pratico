# Tradutor de Libras

Este projeto é um tradutor de Libras que utiliza visão computacional para reconhecer sinais e traduzi-los para texto em português.

## Estrutura do Projeto

```
.
├── main.py
├── pyproject.toml
├── app/
│   ├── app.py
│   ├── model/
│   │   ├── hand_landmarker.task
│   │   └── model.tflite
│   ├── processing/
│   │   ├── __main__.py
│   │   ├── defaults.py
│   │   ├── dict.txt
│   │   ├── labels.txt
│   │   ├── model.py
│   │   └── preprocess.py
│   ├── static/
│   │   └── script.js
│   └── templates/
│       └── index.html
```

## Pré-requisitos

- [UV](https://docs.astral.sh/uv/getting-started/installation/) (gerenciador de dependências Python)
- Python 3.10+

## Instalação

1. Clone o repositório:
    ```sh
    git clone <url-do-repositorio>
    cd DCC082-trabalho-pratico
    ```

2. Instale as dependências:
    ```sh
    uv sync
    ```

## Execução

1. Ative o ambiente virtual:
    ```sh
    source .venv/bin/activate
    ```

2. Execute o servidor Flask, na pasta `app`:
    ```sh
    cd app
    flask run
    ```

3. Acesse o sistema em [http://localhost:5000](http://localhost:5000)

## Funcionamento

- O sistema utiliza a webcam para capturar sinais de Libras.
- Os sinais são processados por modelos de machine learning presentes em `app/model/`.
- O resultado é exibido na interface web, mostrando o vídeo original e o texto traduzido.

## Arquivos Importantes

- `app.py`: Inicializa o servidor Flask.
- `processing/model.py`: Lógica de processamento dos sinais.
- `processing/labels.txt`: Lista de sinais reconhecidos.
- `templates/index.html`: Interface web.

## Licença

Este projeto é apenas para fins acadêmicos.
