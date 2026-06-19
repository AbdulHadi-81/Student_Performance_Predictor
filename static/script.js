const form = document.querySelector("#predictionForm");
const message = document.querySelector("#formMessage");

function getNumber(id) {
    return Number(document.querySelector(id).value);
}

form.addEventListener("submit", (event) => {
    const studyHours = getNumber("#studyHours");
    const attendance = getNumber("#attendance");
    const assignmentsCompleted = getNumber("#assignmentsCompleted");
    const previousMarks = getNumber("#previousMarks");

    message.textContent = "";

    if (studyHours < 0 || studyHours > 12) {
        event.preventDefault();
        message.textContent = "Study hours must be between 0 and 12.";
        return;
    }

    if (attendance < 0 || attendance > 100) {
        event.preventDefault();
        message.textContent = "Attendance must be between 0 and 100.";
        return;
    }

    if (assignmentsCompleted < 0 || assignmentsCompleted > 100) {
        event.preventDefault();
        message.textContent = "Assignments completed must be between 0 and 100.";
        return;
    }

    if (previousMarks < 0 || previousMarks > 100) {
        event.preventDefault();
        message.textContent = "Previous marks must be between 0 and 100.";
    }
});
