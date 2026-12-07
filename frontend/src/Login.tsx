import React, { useState } from "react";

interface LoginProps {
  onLoginSuccess: (user: { username: string; email: string; role: string }) => void;
}

export const AUTH_STORAGE_KEY = "arg_tax_auth_user";

export default function Login({ onLoginSuccess }: LoginProps) {
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [showPassword, setShowPassword] = useState(false);
  const [error, setError] = useState("");
  const [registerNotice, setRegisterNotice] = useState(false);
  const [rememberMe, setRememberMe] = useState(true);
  const [isLoading, setIsLoading] = useState(false);

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    setError("");
    setRegisterNotice(false);

    const trimmedUser = username.trim().toLowerCase();
    const trimmedPass = password.trim();

    if (!trimmedUser || !trimmedPass) {
      setError("Please enter your email/username and password.");
      return;
    }

    setIsLoading(true);

    setTimeout(() => {
      if (
        (trimmedUser === "admin" ||
          trimmedUser === "admin@argtax.com" ||
          trimmedUser === "admin@arg.com") &&
        trimmedPass === "admin"
      ) {
        const userData = {
          username: "admin",
          email: "admin@argtax.com",
          role: "Administrator",
        };

        if (rememberMe) {
          localStorage.setItem(AUTH_STORAGE_KEY, JSON.stringify(userData));
        } else {
          sessionStorage.setItem(AUTH_STORAGE_KEY, JSON.stringify(userData));
        }

        onLoginSuccess(userData);
      } else {
        setError("Invalid email or password.");
        setIsLoading(false);
      }
    }, 200);
  };

  const handleRegisterClick = (e: React.MouseEvent) => {
    e.preventDefault();
    setError("");
    setRegisterNotice(true);
  };

  return (
    <div className="login-page-clean">
      <div className="login-card-clean">
        {/* Logo & Header */}
        <div className="login-clean-header">
          <img
            src="/arg-logo.svg"
            alt="ARG Logo"
            className="login-clean-logo"
            onError={(e) => {
              (e.currentTarget as HTMLElement).style.display = "none";
            }}
          />
          <h2>ARG Tax Portal</h2>
          <p>Sign in to your account</p>
        </div>

        {/* Error Alert */}
        {error && (
          <div className="login-clean-error">
            <span>{error}</span>
          </div>
        )}

        {/* Register Info Notice */}
        {registerNotice && (
          <div className="login-clean-info">
            <span>Registration is currently invite-only. Contact your system administrator for access.</span>
          </div>
        )}

        {/* Login Form */}
        <form onSubmit={handleSubmit} className="login-clean-form">
          <div className="form-field-clean">
            <label htmlFor="username">Email or Username</label>
            <input
              id="username"
              type="text"
              placeholder="Enter your email or username"
              value={username}
              onChange={(e) => {
                setUsername(e.target.value);
                setRegisterNotice(false);
              }}
              autoFocus
            />
          </div>

          <div className="form-field-clean">
            <div className="password-label-row">
              <label htmlFor="password">Password</label>
              <span
                className="toggle-password-text"
                onClick={() => setShowPassword(!showPassword)}
              >
                {showPassword ? "Hide" : "Show"}
              </span>
            </div>
            <input
              id="password"
              type={showPassword ? "text" : "password"}
              placeholder="Enter your password"
              value={password}
              onChange={(e) => {
                setPassword(e.target.value);
                setRegisterNotice(false);
              }}
            />
          </div>

          <div className="form-clean-options">
            <label className="remember-checkbox">
              <input
                type="checkbox"
                checked={rememberMe}
                onChange={(e) => setRememberMe(e.target.checked)}
              />
              <span>Remember me</span>
            </label>
            <a
              href="#forgot"
              className="forgot-password-link"
              onClick={(e) => {
                e.preventDefault();
                setError("Please contact your administrator to reset your password.");
              }}
            >
              Forgot password?
            </a>
          </div>

          <button
            type="submit"
            className="login-clean-btn"
            disabled={isLoading}
          >
            {isLoading ? "Signing in..." : "Sign In"}
          </button>

          <div className="login-register-row">
            <span>Don't have an account?</span>
            <button
              type="button"
              className="register-link-btn"
              onClick={handleRegisterClick}
            >
              Register
            </button>
          </div>
        </form>

        <div className="login-clean-footer">
          <span>ARG Tax & Corporate Law Advisory System</span>
        </div>
      </div>
    </div>
  );
}
