class Chatbox {
    constructor() {
        this.args = {
            chatBox: document.querySelector('.chatbox__messages'),
            sendButton: document.querySelector('.send__button'),
            inputField: document.querySelector('#user-input'),
            clearBtn: document.querySelector('#clear-btn')
        }
        this.messages = [];
    }

    display() {
        const {sendButton, inputField, clearBtn} = this.args;

        sendButton.addEventListener('click', () => this.onSendButton(inputField))

        inputField.addEventListener("keyup", ({key}) => {
            if (key === "Enter") {
                this.onSendButton(inputField)
            }
        })
        
        clearBtn.addEventListener('click', () => this.clearChat())
    }

    clearChat() {
        this.messages = [];
        this.updateChatText();
        
        // Reset symptoms on backend
        fetch('/reset', { method: 'POST' }).catch(e => console.error(e));
        
        // Add welcome message back
        setTimeout(() => {
            let msg2 = { name: "Aura", message: "Hello! I am Aura, your AI Public Health Assistant. I'm here to provide information about diseases, symptoms, and preventive guidance. How can I help you today?" };
            this.messages.push(msg2);
            this.updateChatText();
        }, 300);
    }

    onSendButton(inputField) {
        let text1 = inputField.value;
        if (text1 === "") {
            return;
        }

        let msg1 = { name: "User", message: text1 }
        this.messages.push(msg1);
        this.updateChatText();
        
        inputField.value = ''
        
        // Add typing indicator
        this.showTypingIndicator();

        fetch('/predict', {
            method: 'POST',
            body: JSON.stringify({ message: text1 }),
            mode: 'cors',
            headers: {
              'Content-Type': 'application/json'
            },
          })
          .then(r => r.json())
          .then(r => {
            this.removeTypingIndicator();
            let msg2 = { name: "Aura", message: r.answer };
            this.messages.push(msg2);
            this.updateChatText();
        }).catch((error) => {
            console.error('Error:', error);
            this.removeTypingIndicator();
            let msg2 = { name: "Aura", message: "Sorry, I am having trouble connecting to my brain right now. Please try again later." };
            this.messages.push(msg2);
            this.updateChatText();
        });
    }

    showTypingIndicator() {
        const {chatBox} = this.args;
        let html = `
            <div class="messages__item messages__item--operator" id="typing-indicator">
                <div class="msg-bubble">
                    <div class="typing-indicator">
                        <div class="dot"></div>
                        <div class="dot"></div>
                        <div class="dot"></div>
                    </div>
                </div>
            </div>`;
        chatBox.insertAdjacentHTML('beforeend', html);
        this.scrollToBottom();
    }

    removeTypingIndicator() {
        const indicator = document.getElementById('typing-indicator');
        if (indicator) {
            indicator.remove();
        }
    }

    updateChatText() {
        const {chatBox} = this.args;
        let html = '';
        
        // Default welcome message if array is empty (initial load)
        if (this.messages.length === 0) {
            html += `
            <div class="messages__item messages__item--operator">
                <div class="msg-bubble">
                    <div class="msg-content">
                        Hello! I am Aura, your AI Public Health Assistant. I'm here to provide information about diseases, symptoms, and preventive guidance. How can I help you today?
                    </div>
                </div>
            </div>`;
        }

        this.messages.slice().forEach(function(item, index) {
            if (item.name === "Aura")
            {
                html += `
                <div class="messages__item messages__item--operator">
                    <div class="msg-bubble">
                        <div class="msg-content">${item.message}</div>
                    </div>
                </div>`
            }
            else
            {
                html += `
                <div class="messages__item messages__item--visitor">
                    <div class="msg-bubble">
                        <div class="msg-content">${item.message}</div>
                    </div>
                </div>`
            }
          });

        chatBox.innerHTML = html;
        this.scrollToBottom();
    }
    
    scrollToBottom() {
        const {chatBox} = this.args;
        chatBox.scrollTop = chatBox.scrollHeight;
    }
}

const chatbox = new Chatbox();
chatbox.display();
