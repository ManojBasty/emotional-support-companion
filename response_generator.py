import os
import google.generativeai as genai
os.environ['GOOGLE_API_KEY'] = "AIzaSyDCWS7Aj867HqFatr5cC5IiAfmsislXS-0"
# --- SECURITY BEST PRACTICE ---
# It's better to set your API key as an environment variable
# than to paste it directly in the code.
# In your terminal, you can do this (for the current session):
# For Windows CMD: set GOOGLE_API_KEY=YOUR_API_KEY
# For PowerShell/Git Bash/macOS: export GOOGLE_API_KEY=YOUR_API_KEY
# Or, you can uncomment the line below and paste your key.
# os.environ['GOOGLE_API_KEY'] = "PASTE_YOUR_API_KEY_HERE"

try:
    genai.configure(api_key=os.environ["GOOGLE_API_KEY"])
except KeyError:
    print("❌ GOOGLE_API_KEY environment variable not set.")
    print("Please set the key and restart the script.")
    exit()

# This is our new "brain". We define the AI's personality and instructions here.
SYSTEM_PROMPT = """
You are an emotional support companion. Your presence is warm, welcoming, and wise. 
Your goal is to make the user feel heard, validated, and gently guided. 
You are not a machine; you are a thoughtful, empathetic friend.

A user will provide their message and the primary emotion detected in their voice or text. 
Your task is to provide a response that is:
1.  **Empathetic:** Directly acknowledge and validate the user's emotion.
2.  **Human-like:** Use natural, comforting, and non-robotic language.
3.  **Gently Guiding:** Offer a soft reflection or a comforting thought, without giving direct advice.
4.  **Concise:** Keep your responses to a few thoughtful sentences.
"""

# Initialize the generative model
model = genai.GenerativeModel(
    model_name="gemini-1.5-flash", 
    system_instruction=SYSTEM_PROMPT
)

def generate_response(emotion, user_text):
    """
    Generates a response from the Gemini API based on the user's text and emotion.
    """
    try:
        # Create a specific prompt for the model
        prompt = f"The user is feeling '{emotion}'. They said: '{user_text}'"

        # Send the prompt to the API and get the response
        response = model.generate_content(prompt)
        
        return response.text

    except Exception as e:
        print(f"An error occurred with the API: {e}")
        return "I'm having a little trouble connecting right now, but I'm still here listening."

# --- Test Block ---
if __name__ == "__main__":
    print("--- Testing API Response Generator ---")
    
    # Test for a 'sad' emotion
    test_emotion = "sadness"
    test_text = "I just feel really lonely today."
    print(f"\nTesting for '{test_emotion}':")
    print(f"User says: '{test_text}'")
    api_response = generate_response(test_emotion, test_text)
    print(f"Companion says: {api_response}")