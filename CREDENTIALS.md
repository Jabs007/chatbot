# PHC Chatbot - Access Credentials

## 🔐 Current Login Credentials

### Superset Dashboards
- **URL:** http://localhost:8088
- **Username:** `admin`
- **Password:** `admin`
- **Role:** Admin (full access)

> ⚠️ **For Production:** Change this password immediately!
> Go to: Settings → Profile → Change Password

### RabbitMQ Management
- **URL:** http://localhost:15673
- **Username:** `user`
- **Password:** `password`

### ClickHouse Database
- **URL:** http://localhost:8123
- **Username:** `default`
- **Password:** *(blank/empty)*
- **Database:** `default`

### PostgreSQL Database
- **Host:** localhost
- **Port:** 5433
- **Database:** phc_db
- **Username:** `user`
- **Password:** `password`

---

## 🔧 How to Set Secure Passwords

### 1. Superset - Change Admin Password

**Option A: Through Web UI (Recommended)**
1. Login to http://localhost:8088 with admin/admin
2. Click your username (top right) → **Profile**
3. Click **Password** tab
4. Enter current password: `admin`
5. Enter new strong password
6. Click **Save**

**Option B: Command Line**
```powershell
docker exec -it phc-superset superset fab reset-password admin
# Follow prompts to enter new password
```

### 2. ClickHouse - Set Password

Edit `docker-compose.yml`:
```yaml
clickhouse:
  environment:
    - CLICKHOUSE_USER=default
    - CLICKHOUSE_PASSWORD=YourSecurePassword123!
    - CLICKHOUSE_DEFAULT_ACCESS_MANAGEMENT=1
```

Then restart:
```powershell
docker-compose restart clickhouse
```

### 3. PostgreSQL - Change Password

```powershell
docker exec -it phc-postgres psql -U user -d phc_db -c "ALTER USER user WITH PASSWORD 'YourNewSecurePassword123!';"
```

Then update `.env` file:
```
DATABASE_URL=postgresql://user:YourNewSecurePassword123!@phc-postgres:5432/phc_db
```

Restart services:
```powershell
docker-compose restart web worker
```

### 4. RabbitMQ - Change Password

```powershell
docker exec phc-rabbitmq rabbitmqctl change_password user YourNewSecurePassword123!
```

---

## 📋 Recommended Production Passwords

| Service | Current | Recommended |
|---------|---------|-------------|
| Superset Admin | `admin` | 16+ chars, mixed case, numbers, symbols |
| ClickHouse | (blank) | Required in production |
| PostgreSQL | `password` | 16+ chars, unique |
| RabbitMQ | `password` | 16+ chars, unique |

**Password Requirements:**
- Minimum 12 characters (16+ recommended)
- Mix of uppercase and lowercase
- At least one number
- At least one special character
- Not used in other services
- Changed every 90 days

---

## 🎯 For Presentation/Demo Use

For your presentation, you can use these **demo credentials**:

### Superset (Demo Account)
- **Username:** `demo`
- **Password:** `PHC2024!`

To create this:
1. Login as admin/admin
2. Go to: Security → List Users → + (Add)
3. Create user:
   - First Name: Demo
   - Last Name: User
   - Username: demo
   - Password: PHC2024!
   - Email: demo@phc.go.ke
   - Role: Admin
4. Click **Save**

### Updated Presentation URLs

Update your presentation handout with:

```
Superset Dashboards: http://localhost:8088
  Login: demo / PHC2024!

RabbitMQ Monitor: http://localhost:15673
  Login: user / password

ClickHouse Data: http://localhost:8123
  Login: default / [no password]
```

---

## 🔒 Security Checklist for Production

- [ ] Change all default passwords
- [ ] Enable HTTPS/TLS for all services
- [ ] Restrict database access to internal network only
- [ ] Enable audit logging
- [ ] Set up regular password rotation (90 days)
- [ ] Implement role-based access control
- [ ] Enable two-factor authentication (where available)
- [ ] Review and restrict API access
- [ ] Set up intrusion detection
- [ ] Regular security audits

---

## 📞 Support

If you need help resetting passwords or have access issues:

1. Check container logs: `docker logs phc-superset`
2. Reset Superset admin: `docker exec phc-superset superset fab reset-password admin`
3. Recreate containers with new env vars in `.env` file

---

**Last Updated:** 2026-06-04  
**Version:** 1.0