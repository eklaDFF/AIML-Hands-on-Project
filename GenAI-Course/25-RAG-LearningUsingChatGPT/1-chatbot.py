import requests
import json

class LocalChatbot:
    def __init__(
        self,
        model_name, 
        system_prompt=(
            "You are a helpful AI/ML tutor. "
            "Explain concepts clearly and step by step."
        ),
        temperature=0.3,
        num_predict=300
    ):
        self.model_name = model_name
        self.api_key = 'http://localhost:11434/api/chat'
        self.system_prompt = system_prompt

        self.temperature=0.3
        self.num_predict=num_predict
        
        self.messages = [
            {
                "role": "system",
                "content": self.system_prompt
            }
        ]

    def ask(self, user_prompt):
        self.messages.append(
            {
                "role": "user",
                "content": user_prompt
            }
        )

        self.limit_history()

        payload = {
            "model": self.model_name,
            "messages": self.messages,
            "stream": True,
            "options": {
                "temperature": self.temperature,
                "num_predict": self.num_predict
            }
        }

        complete_response = ""

        try:
            with requests.post(
                self.api_key,
                json=payload,
                timeout=120,
                stream=True
            ) as response:
                
                response.raise_for_status()
                
                for line in response.iter_lines():
                    if not line:
                        continue
                    data = json.loads(line.decode('utf-8'))

                    if "message" in data:
                        token = data["message"]["content"]

                        print(token, end="", flush=True)
                        complete_response += token

        except requests.exceptions.ConnectionError:
            return (
                "Error: Ollama is not running. "
                "Ensure Ollama is running."
            )

        except requests.exceptions.Timeout:
            return (
                "The Model took too long to respond"
            )

        except requests.exceptions.HTTPError as error:
            return f'HTTP error occured: {error}'

        self.messages.append(
            {
                "role": "assistant",
                "content": complete_response
            }
        )

        return complete_response

    def reset(self):
        self.messages = [
            {
                "role": "system",
                "content": self.system_prompt
            }
        ]

    def limit_history(self, max_messages=12):
        system_message = self.messages[0]
        recent_messages = self.messages[-max_messages:]

        self.messages = [system_message] + recent_messages

def main():
    chatbot = LocalChatbot("llama3")
    print("Local LLM Chatbot started.")
    print("Type `reset` to clear the conversation.")
    print("Type `exit` to quit.")

    while True:
        user_input = input("You: ").strip()

        if not user_input:
            continue

        if user_input.lower() == 'exit':
            print("Goodbye!")
            break

        if user_input.lower() == 'reset':
            chatbot.reset()
            print("conversation reset.")
            continue

        print("\nAssistant: ")
        chatbot.ask(user_input)
        print("\n\n\n")

if __name__ == "__main__":
    main()