import torch
def evaluate(model, loader, criterion, device):

    model.eval()

    running_loss = 0
    correct = 0
    total = 0


    with torch.no_grad():

        for images, labels in loader:

            images = images.to(device)
            labels = labels.to(device)


            outputs = model(images)

            loss = criterion(
                outputs,
                labels
            )


            running_loss += loss.item()


            _, predicted = torch.max(
                outputs,
                1
            )

            total += labels.size(0)

            correct += (
                predicted == labels
            ).sum().item()


    return (
        running_loss / len(loader),
        correct / total
    )