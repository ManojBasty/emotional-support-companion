# Import the functions from our other modules
from text_emotion_analyzer import get_text_emotion
from voice_analyzer import listen_and_process
from response_generator import generate_response

def is_closing_remark(text):
    """
    Checks if the user's text contains any common closing phrases.
    This version is more robust and checks the cleaned-up text.
    """
    closing_phrases = ["goodbye", "bye", "that's all", "i have to go", "talk to you later", "end conversation"]
    # .strip() removes leading/trailing whitespace
    clean_text = text.lower().strip()
    return any(phrase in clean_text for phrase in closing_phrases)

def main():
    """
    The main function to run the emotional support companion.
    """
    print("👋 Hello! I'm your emotional support companion. I'm here to listen.")
    
    while True:
        # --- NEW: A more explicit and robust input prompt ---
        user_input = input("You: (Type 'v' for voice, 'q' to quit, or enter your message) ")

        # --- NEW: Centralized exit check at the beginning of the loop ---
        if user_input.lower().strip() == 'q' or is_closing_remark(user_input):
            break # Exit the loop immediately

        conversation_text = ""
        chosen_emotion = "neutral"

        if user_input.lower().strip() == 'v':
            # --- Handle Voice Input ---
            print("\nSwitching to voice mode...")
            transcribed_text, voice_emotion, voice_confidence = listen_and_process()
            
            if not transcribed_text:
                print("I'm sorry, I didn't catch that. Let's try again.")
                continue

            conversation_text = transcribed_text
            
            # Re-check for closing remarks from voice
            if is_closing_remark(conversation_text):
                break
            
            # Analyze text emotion and choose the primary emotion
            text_emotion, _ = get_text_emotion(conversation_text)
            if voice_emotion != 'neu' and voice_confidence > 0.6:
                chosen_emotion = voice_emotion
            else:
                chosen_emotion = text_emotion
        
        else:
            # --- Handle Text Input ---
            conversation_text = user_input
            chosen_emotion, _ = get_text_emotion(conversation_text)
        
        # --- Generate and deliver the response ---
        if conversation_text: # Only generate a response if we have text
            print("\nCompanion is thinking...")
            response = generate_response(chosen_emotion, conversation_text)
            print(f"Companion: {response}\n")

    # Final goodbye message is now printed only once after the loop ends
    print("\nCompanion: Take care. I'm always here if you need me. Goodbye! ❤️")

if __name__ == "__main__":
    main()