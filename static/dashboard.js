const data = window.dashboardData;

const chartColors = {
    blue: "rgba(37, 99, 235, 0.78)",
    teal: "rgba(15, 118, 110, 0.78)",
    amber: "rgba(217, 119, 6, 0.78)",
    red: "rgba(190, 18, 60, 0.78)",
    grid: "rgba(102, 112, 133, 0.18)",
};

const baseOptions = {
    responsive: true,
    maintainAspectRatio: false,
    plugins: {
        legend: {
            labels: {
                boxWidth: 14,
                color: "#1f2937",
            },
        },
    },
    scales: {
        x: {
            grid: {
                display: false,
            },
            ticks: {
                color: "#667085",
            },
        },
        y: {
            beginAtZero: true,
            grid: {
                color: chartColors.grid,
            },
            ticks: {
                color: "#667085",
                precision: 0,
            },
        },
    },
};

new Chart(document.querySelector("#attendanceChart"), {
    type: "bar",
    data: {
        labels: data.attendance_chart.labels,
        datasets: [
            {
                label: "Students",
                data: data.attendance_chart.counts,
                backgroundColor: chartColors.blue,
                borderRadius: 6,
            },
        ],
    },
    options: baseOptions,
});

new Chart(document.querySelector("#marksChart"), {
    type: "bar",
    data: {
        labels: data.marks_chart.labels,
        datasets: [
            {
                label: "Students",
                data: data.marks_chart.counts,
                backgroundColor: chartColors.teal,
                borderRadius: 6,
            },
        ],
    },
    options: baseOptions,
});

new Chart(document.querySelector("#categoryChart"), {
    type: "doughnut",
    data: {
        labels: data.category_chart.labels,
        datasets: [
            {
                data: data.category_chart.counts,
                backgroundColor: [
                    chartColors.teal,
                    chartColors.blue,
                    chartColors.amber,
                    chartColors.red,
                ],
                borderColor: "#ffffff",
                borderWidth: 3,
            },
        ],
    },
    options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
            legend: {
                position: "bottom",
                labels: {
                    color: "#1f2937",
                    padding: 16,
                },
            },
        },
    },
});
