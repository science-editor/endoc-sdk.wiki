# Obtaining API Key

1. **Obtain Your API Key:**
   - Visit [https://endoc.ethz.ch](https://endoc.ethz.ch) and sign up using your Switch Edu-ID credentials.
   - After logging in, click on the **Account** option in the side panel.
   - Under the **Developer API** section, click **Generate** to create a new API key.
   - Copy the generated API key for later use.

2. **Create a `.env` File:**
   - In your project's root directory, create a file named `.env`.
   - Add your API key to the file using the following format:
     ```
     API_KEY=your_api_key_here
     ```
   - If you want to use gpt-4o for summary generation, add your openai API key to the file using the following format:
     ```
     OPENAI_API_KEY=your_api_key_here
     ```

# Setting up the Environment

- **Load Environment Variables:**
   - Install [python-dotenv](https://pypi.org/project/python-dotenv/) if you haven't already:
     ```bash
     pip install python-dotenv
     ```
   - In your Python script, load the environment variables at the very start:
     ```python
     from dotenv import load_dotenv
     load_dotenv()
     import os 
     api_key = os.getenv("API_KEY")
     ```
- **Install All Dependencies:**

   ```bash
   pip install endoc 
   pip install pydantic 
   pip install openai
   ```
- **Import All Packages:**

   ```python
   import endoc
   from endoc import EndocClient, register_service

   import openai
   from openai import OpenAI

  import json 
  from typing import List, Dict
  from datetime import datetime 
  ```
- **Set Up API Clients:**
  
  ```python
  client_openai = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
  client = EndocClient(api_key)
  ```
  
  

