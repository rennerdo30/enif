//! `enif user …` and `enif apikey …`: offline management of the auth store. A running server
//! picks up the changes within a few seconds.

use std::io::BufRead;

use chrono::{Duration, Utc};
use clap::Subcommand;
use enif_core::Role;
use enif_server::auth::AuthService;
use enif_server::auth::store::{KeyScope, StoreError, default_store_path};
use enif_server::auth::token::random_token;

/// Length of generated passwords (characters of a 256-bit token).
const GENERATED_PASSWORD_CHARS: usize = 20;
const MAX_KEY_EXPIRY_DAYS: i64 = 3650;

#[derive(Debug, Subcommand)]
pub enum UserAction {
    /// List accounts.
    List,
    /// Create an account. Without --password-stdin a random password is generated and printed once.
    Add {
        username: String,
        #[arg(long, default_value = "viewer", value_parser = parse_role)]
        role: Role,
        /// Read the password from the first line of standard input.
        #[arg(long)]
        password_stdin: bool,
    },
    /// Set a new password (generated unless --password-stdin is given).
    Passwd {
        username: String,
        #[arg(long)]
        password_stdin: bool,
    },
    /// Change an account's role.
    Role {
        username: String,
        #[arg(value_parser = parse_role)]
        role: Role,
    },
    /// Disable or re-enable an account (disabling signs it out everywhere).
    Disable {
        username: String,
        #[arg(long)]
        undo: bool,
    },
    /// Delete an account and the API keys it created.
    Remove { username: String },
}

#[derive(Debug, Subcommand)]
pub enum KeyAction {
    /// List API keys.
    List,
    /// Create a key; the secret is printed once.
    Create {
        name: String,
        /// inference (only /v1), viewer, operator or admin.
        #[arg(long, default_value = "inference", value_parser = parse_scope)]
        scope: KeyScope,
        #[arg(long)]
        expires_days: Option<i64>,
    },
    /// Revoke a key by id or name.
    Revoke { key: String },
}

fn parse_role(value: &str) -> Result<Role, String> {
    Role::parse(value).ok_or_else(|| "expected admin, operator or viewer".to_string())
}

fn parse_scope(value: &str) -> Result<KeyScope, String> {
    KeyScope::parse(value)
        .ok_or_else(|| "expected inference, viewer, operator or admin".to_string())
}

fn open_store() -> Result<AuthService, StoreError> {
    AuthService::open(default_store_path())
}

fn read_or_generate_password(
    from_stdin: bool,
) -> Result<(String, bool), Box<dyn std::error::Error>> {
    if from_stdin {
        let mut line = String::new();
        std::io::stdin().lock().read_line(&mut line)?;
        let password = line.trim_end_matches(['\r', '\n']).to_string();
        return Ok((password, false));
    }
    Ok((
        random_token()
            .chars()
            .take(GENERATED_PASSWORD_CHARS)
            .collect(),
        true,
    ))
}

fn find_user_id(store: &AuthService, username: &str) -> Result<uuid::Uuid, StoreError> {
    store
        .read(|d| d.user_by_name(username).map(|u| u.id))
        .ok_or(StoreError::UserNotFound)
}

pub fn run_user(action: UserAction) -> Result<(), Box<dyn std::error::Error>> {
    let store = open_store()?;
    match action {
        UserAction::List => {
            let users = store.read(|d| d.users.clone());
            if users.is_empty() {
                println!(
                    "No accounts yet. Create the first admin with `enif user add <name> --role admin`."
                );
                return Ok(());
            }
            println!(
                "{:<28} {:<9} {:<9} {:<20}",
                "USERNAME", "ROLE", "STATUS", "LAST SIGN-IN"
            );
            println!("{}", "-".repeat(70));
            for u in users {
                println!(
                    "{:<28} {:<9} {:<9} {:<20}",
                    u.username,
                    u.role.as_str(),
                    if u.disabled { "disabled" } else { "active" },
                    u.last_login_at
                        .map(|t| t.format("%Y-%m-%d %H:%M").to_string())
                        .unwrap_or_else(|| "never".into())
                );
            }
        }
        UserAction::Add {
            username,
            role,
            password_stdin,
        } => {
            let (password, generated) = read_or_generate_password(password_stdin)?;
            let user = store.write(|d| d.create_user(&username, Some(&password), role))?;
            println!("Created {} '{}'.", user.role.as_str(), user.username);
            if generated {
                println!("Password: {password}");
                println!("Store it now; it is not shown again.");
            }
        }
        UserAction::Passwd {
            username,
            password_stdin,
        } => {
            let id = find_user_id(&store, &username)?;
            let (password, generated) = read_or_generate_password(password_stdin)?;
            store.write(|d| d.update_user(id, None, None, Some(&password)))?;
            println!("Password changed for '{username}'; existing sessions were signed out.");
            if generated {
                println!("New password: {password}");
            }
        }
        UserAction::Role { username, role } => {
            let id = find_user_id(&store, &username)?;
            store.write(|d| d.update_user(id, Some(role), None, None))?;
            println!("'{username}' is now {}.", role.as_str());
        }
        UserAction::Disable { username, undo } => {
            let id = find_user_id(&store, &username)?;
            store.write(|d| d.update_user(id, None, Some(!undo), None))?;
            println!(
                "'{username}' {}.",
                if undo { "enabled" } else { "disabled" }
            );
        }
        UserAction::Remove { username } => {
            let id = find_user_id(&store, &username)?;
            store.write(|d| d.delete_user(id))?;
            println!("Removed '{username}'.");
        }
    }
    Ok(())
}

pub fn run_key(action: KeyAction) -> Result<(), Box<dyn std::error::Error>> {
    let store = open_store()?;
    match action {
        KeyAction::List => {
            let keys = store.read(|d| d.api_keys.clone());
            if keys.is_empty() {
                println!("No API keys.");
                return Ok(());
            }
            println!(
                "{:<36}  {:<20} {:<10} {:<16} {:<12}",
                "ID", "NAME", "SCOPE", "KEY", "EXPIRES"
            );
            println!("{}", "-".repeat(98));
            for k in keys {
                println!(
                    "{:<36}  {:<20} {:<10} {:<16} {:<12}",
                    k.id,
                    k.name,
                    k.scope.as_str(),
                    k.display,
                    k.expires_at
                        .map(|t| t.format("%Y-%m-%d").to_string())
                        .unwrap_or_else(|| "never".into())
                );
            }
        }
        KeyAction::Create {
            name,
            scope,
            expires_days,
        } => {
            let expires_at = expires_days
                .filter(|d| *d > 0)
                .map(|d| Utc::now() + Duration::days(d.min(MAX_KEY_EXPIRY_DAYS)));
            let (key, secret) =
                store.write(|d| Ok(d.create_api_key(&name, scope, None, expires_at)))?;
            println!("Created API key '{}' ({}).", key.name, key.scope.as_str());
            println!("{secret}");
            println!("Store it now; it is not shown again.");
        }
        KeyAction::Revoke { key } => {
            // Names need not be unique: an ambiguous name must not revoke an arbitrary key.
            let matches: Vec<_> = store.read(|d| {
                d.api_keys
                    .iter()
                    .filter(|k| k.id.to_string() == key || k.name == key)
                    .map(|k| k.id)
                    .collect()
            });
            let id = match matches.as_slice() {
                [] => return Err(StoreError::KeyNotFound.into()),
                [id] => *id,
                _ => {
                    return Err(format!(
                        "{} keys are named '{key}'; revoke one by its id (see `enif apikey list`)",
                        matches.len()
                    )
                    .into());
                }
            };
            store.write(|d| d.revoke_api_key(id))?;
            println!("Revoked.");
        }
    }
    Ok(())
}
