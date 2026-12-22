# FedStream

FedStream explores whether predicting mobile bandwidth can reduce video stalls while phones train a shared model under battery constraints.

## Week 1

Start with the [shared model format](together/week1/README.md) or [run the format checks in Colab](https://colab.research.google.com/github/nagnitin/FedStream/blob/main/together/week1/model_format.ipynb). Each example uses the previous **10 seconds** to predict the next **5 seconds** in **Mbps**.

| Team | Week 1 work | Entry point |
| --- | --- | --- |
| [Student 1](student1/week1/) | Prepare Irish 4G traces at one-second intervals | [Data notebook](https://colab.research.google.com/github/nagnitin/FedStream/blob/main/student1/week1/FedStream_Student1.ipynb) |
| [Student 2](student2/week1/) | Replay traces and measure video stalls | [Streaming notebook](https://colab.research.google.com/github/nagnitin/FedStream/blob/main/student2/week1/FedStream_Student2.ipynb) |
| [Student 3](student3/week1/) | Train a simple model on ten simulated phones | [Flower notebook](https://colab.research.google.com/github/nagnitin/FedStream/blob/main/student3/week1/flower.ipynb) |
| [Student 4](student4/week1/) | Simulate charge and battery drain | [Battery simulation guide](student4/week1/README.md) |
| [Together](together/week1/) | Define and verify the shared input and output | [Format notebook](together/week1/model_format.ipynb) |

Keep individual work under `studentN/week1/` and shared work under `together/week1/`. Each folder has a README and the files needed for that contribution.
