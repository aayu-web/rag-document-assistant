
from feedback import (
    initialize_feedback_db,
    save_feedback,
    get_feedback
)

initialize_feedback_db()

save_feedback(
    question="What is gradient descent?",
    rewritten_query="Explain gradient descent",
    answer="Gradient descent is an optimization algorithm.",
    rating="like"
)

save_feedback(
    question="What is backpropagation?",
    rewritten_query="Explain backpropagation",
    answer="Backpropagation calculates gradients.",
    rating="dislike",
    comment="The explanation was incomplete."
)

print(get_feedback())
