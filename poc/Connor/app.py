import openai
from flask import Flask, request, render_template, jsonify
from openai import OpenAI

app = Flask(__name__)

client = OpenAI(api_key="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")
def getCoachingAdvice(board_state, player_moves): #Create the prompt and send it off to the api call
    prompt = f"""
            Current tic-tac-toe board:
            {board_state}
            
            I am playing as the X's and have made {player_moves} moves so far. Act as an expert tic-tac-toe coach and analyze my gameplay:
            Provide suggestions for improvement in my strategy in an encouraging way. Try not to ruin the fun in the game, perhaps the hints should be suggestive rather than definitive.
            Ensure the response is under 150 words.
            """

    try:
        response = client.chat.completions.create( #Generate the response < 150 words from an expert tic tac toe coach
        model="gpt-3.5-turbo",
        messages=[
            {"role": "system", "content": "You are an expert tic-tac-toe coach who gives clear, helpful advice with strategic insights."},
            {"role": "user", "content": prompt}
            ],
            max_tokens=150,
            temperature=0.7
        )

        return response.choices[0].message.content #return the response

    except Exception as e:
        return f"Sorry, coaching unavailable: {str(e)}"

@app.route('/') #Home page, just render the html gameboard automatically
def home():
    return render_template('index.html')

@app.route('/coach', methods=['POST']) #When player wants to be coached the post @ /coach is created
def get_coaching():
    data = request.json #get all game info
    board_state = data.get('board_state') #where x's and o's are on the board
    move_count = data.get('move_count', 0) # number of moves made by player so far

    coaching_response = getCoachingAdvice(board_state, move_count) #call the prompt method getCoachingAdvice
    return jsonify({'coaching': coaching_response}) #return the api call response

if __name__ == '__main__':
    app.run(debug=True, port=5000)