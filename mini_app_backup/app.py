from flask import (
    Flask,
    render_template,
    request,
    redirect,
    url_for,
    session
)

app = Flask(__name__)

app.secret_key = "abc123"

@app.route("/")
def home():
    return redirect(
        url_for("login")
    )

@app.route("/login", methods=["GET", "POST"])
def login():

    if "user" in session:
        return redirect(
            url_for("dashboard")
        )

    if request.method == "POST":

        username = request.form["username"]
        password = request.form["password"]

        if username == "admin" and password == "1234":

            session["user"] = username

            return redirect(
                url_for("dashboard")
            )

        else:
            return "Invalid Credentials"

    return render_template("login.html")


@app.route("/dashboard")
def dashboard():

    if "user" not in session:
        return redirect(
            url_for("login")
        )

    user = session["user"]

    return render_template(
        "dashboard.html",
        user=user
    )


@app.route("/logout")
def logout():

    session.pop("user")

    return redirect(
        url_for("login")
    )

if __name__ == "__main__":
    app.run(debug=True)