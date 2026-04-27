1- Run python virtual environment:

Inside of cs475 directory, run the following commands

`python -m venv venv`
`venv\Scripts\activate` (`source venv/bin/activate` for mac)

(note if you're using mac: `python` command may not exist, try replacing it with `python3`).

2- Install dependencies:

`pip install -r requirements.txt`

2.1- If you have added new dependencies, run the following command to update the requirements.txt file:

Inside virtual environment in cs475 directory

`pip freeze > requirements.txt`

3- Run the backend inside cs475/src directory:

`python sanitizer.py`

4- Run the frontend:

right click on sanitizer_tester.html and click 'open with live server' (you may need to install the live server extension for vscode)

5- Ensure a model is downloaded in ollama. For this I used gemma4:e4b but you can use any model you want. To download a model, run the following command in your terminal:

`ollama pull gemma4:e4b` (or replace 'gemma4:e4b' with the model you want to use. see ollama's website for models)

6- ensure Ollama is running and model is accessible:

Inside a separate terminal on your PC (windows):

`ollama serve` (note: you may not have to do this on mac.)

Additional notes:

You may need to set your environment variable for web requests to reach ollama, otherwise you may encounter CORS issues. For windows, click windows key -> search 'environment variables' -> click 'edit the system environment variables' -> click 'environment variables' -> under 'system variables' click 'new' -> set variable name to 'OLLAMA_ORIGINS' and variable value to '*' (will allow requests from all origins) -> click OK